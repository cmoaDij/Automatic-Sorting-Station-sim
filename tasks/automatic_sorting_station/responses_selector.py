"""Choose one locally authorized skill with the Responses API."""

import base64
from dataclasses import asdict
import json

from station_skills import StationError, ToolCall, check_call


MODEL = "gpt-6.2-sol"
REASONING_EFFORT = "medium"
NAMESPACE = "sorting_station"
INSTRUCTIONS = (
    "Select exactly one of the offered workstation functions. The local controller authorizes, executes and "
    "verifies every motion. Use only the offered names and parameters for the current observation. Treat the "
    "D435 frames and previous tool output as observations. After an obstruction choose reobserve if the scene "
    "can be inspected, or pause if an operator is needed. Never infer successful execution from your own call."
)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}.")
        result[key] = value
    return result


def checkpoint_evidence(guidance):
    """Keep the latest measurements next to the camera views, after historical cases."""
    checkpoint = guidance["checkpoint"]
    phase = checkpoint["subgoal"]
    facts = checkpoint["current"]["facts"]
    lines = [f"Current subgoal: {phase}. Current measured state: {json.dumps(facts)}."]
    history = guidance["short_term"]
    if history and history[-1]["subgoal"] == phase:
        prior = history[-1]["before"]["facts"]
        changes = {k: [prior.get(k), v] for k, v in facts.items() if prior.get(k) != v}
        lines.append(f"Measured changes since the previous checkpoint (before, now): {json.dumps(changes)}.")
    if phase == "place_vial" and facts["held"] is True and facts["target"] == "empty":
        lines.append("The gripper still holds the vial. The destination is empty. Placement is pending.")
        if facts["clearance"] is True:
            lines.append("Fresh inspection confirmed insertion clearance.")
    lines.append("Call one offered action. Justify that call in one sentence using the current evidence.")
    return " ".join(lines)


class ResponsesSelector:
    def __init__(self, client=None, *, chatgpt_plan=None, model=MODEL, deadline_s=15.0, event=None):
        self.model = model
        self.oauth = None
        if chatgpt_plan is not None:
            from jh_arm.auth.chatgpt_oauth import ChatGPTOAuthSession, CredentialStore

            store = CredentialStore(chatgpt_plan)
            if store.active_profile() is None:
                raise StationError("The sorting station has no authorized ChatGPT plan connection.")
            self.oauth = ChatGPTOAuthSession(store, timeout=deadline_s)
        elif client is None:
            from openai import OpenAI

            client = OpenAI(timeout=deadline_s, max_retries=0)
        self.client = client
        self.event = event or (lambda event, data: None)
        self.context = []
        self.pending = None
        self.seen_calls = set()
        self.checkpoint_frame = None
        self.checkpoint_mode = False

    def create(self, request):
        if self.oauth is None:
            return self.client.responses.create(**request)
        with self.oauth.openai_client() as client:
            with client.responses.create(**request, stream=True) as stream:
                for event in stream:
                    if event.type == "response.completed":
                        return event.response
                    if event.type == "response.failed":
                        error = event.response.error
                        raise StationError(f"ChatGPT plan request failed ({error.code if error else 'unknown'}).")
                    if event.type in {"response.incomplete", "error"}:
                        raise StationError(f"ChatGPT plan request ended with {event.type}.")
        raise StationError("The ChatGPT plan stream ended before response.completed.")

    def select(self, instruction, observation, tools, *, guidance=None):
        if self.pending is not None:
            raise StationError("The previous Responses function call has no local result.")
        context = {
            "operator_instruction": instruction,
            "observation": observation.public(),
        }
        instructions = INSTRUCTIONS
        checkpoint = guidance.get("checkpoint") if guidance else None
        self.checkpoint_mode = checkpoint is not None
        if guidance is not None:
            context["station_experience"] = guidance
            if checkpoint is not None:
                # Keep past model opinions in the journal. The next visual decision needs observed history.
                context["station_experience"] = {**guidance, "short_term": [
                    {k: v for k, v in step.items() if k != "planner_assessment"} for step in guidance["short_term"]
                ]}
            instructions += (
                " Treat historical cases and lessons as advisory. Use today's images and controller feedback."
                " Include an assessment explaining the evidence for this choice and any change to the plan."
            )
        if checkpoint is not None:
            instructions += (
                " Compare the previous checkpoint image, when supplied, with the current views and measured facts."
                " Track the current subgoal and its verified predecessors. Consult relevant past cases and the"
                " current task history. Choose the offered motion when its prerequisites are visible and consistent."
                " Choose reobserve for ambiguous or regressing visual evidence, or pause if a fresh view cannot"
                " resolve the problem. Describe uncertainty and the next action. Completion requires a new receipt."
            )
        content = [{"type": "input_text", "text": json.dumps(context, allow_nan=False, ensure_ascii=False)}]
        if checkpoint is not None:
            if self.checkpoint_frame and self.checkpoint_frame[0] == checkpoint.get("previous_view"):
                prior_id, frame = self.checkpoint_frame
                content.extend([{"type": "input_text", "text": f"Previous checkpoint {prior_id}"},
                                {"type": "input_image", "detail": "high",
                                 "image_url": "data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii")}])
            content.append({"type": "input_text", "text": f"Current observation {observation.observation_id}"})
        views = observation.planner_views if checkpoint is not None else ()
        if not views:
            views = tuple((None, index) for index in range(len(observation.frames_jpeg)))
        for label, index in views:
            if label is not None:
                content.append({"type": "input_text", "text": label})
            frame = observation.frames_jpeg[index]
            content.append({"type": "input_image", "detail": "high",
                            "image_url": "data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii")})
        if checkpoint is not None:
            content.append({"type": "input_text", "text": checkpoint_evidence(guidance)})
        message = {"role": "user", "content": content}
        definitions = tools
        if guidance is not None:
            definitions = []
            for tool in tools:
                params = tool["parameters"]
                properties = {**params["properties"], "assessment": {
                    "type": "string", "description": f"Give one short sentence explaining why {tool['name']} fits the current measured state."
                }}
                definitions.append({**tool, "parameters": {**params, "properties": properties,
                                                            "required": [*params["required"], "assessment"]}})
        if self.oauth is not None:
            definitions = [{"type": "namespace", "name": NAMESPACE,
                            "description": "Currently authorized sorting station skills.", "tools": definitions}]
        request = dict(
            model=self.model,
            reasoning={"effort": REASONING_EFFORT},
            instructions=instructions,
            input=[message] if self.checkpoint_mode else [*self.context, message],
            tools=definitions,
            tool_choice="required",
            parallel_tool_calls=False,
            store=False,
            include=["reasoning.encrypted_content"],
        )
        try:
            response = self.create(request)
        except StationError:
            raise
        except Exception as error:
            # Transport errors may carry request data. Record only the type and HTTP status.
            status = getattr(error, "status_code", None)
            raise StationError(f"Responses API request failed ({type(error).__name__}, HTTP {status}).") from None
        if response.status != "completed":
            raise StationError(f"Responses API returned status {response.status!r}.")
        calls = [item for item in response.output if item.type == "function_call"]
        if len(calls) != 1 or not calls[0].call_id or calls[0].status not in (None, "completed"):
            raise StationError("Responses API must return exactly one complete function call.")
        item = calls[0]
        if item.call_id in self.seen_calls or (self.oauth is not None and getattr(item, "namespace", None) != NAMESPACE):
            raise StationError("Unexpected Responses function call identity.")
        try:
            args = json.loads(item.arguments, object_pairs_hook=unique_object)
        except (ValueError, TypeError) as error:
            raise StationError("Invalid function arguments in Responses API output.") from error
        if not isinstance(args, dict):
            raise StationError("Expected a function argument object.")
        self.assessment = None
        if guidance is not None:
            reason = args.pop("assessment", None)
            if not isinstance(reason, str) or not reason.strip():
                raise StationError("The station planner did not explain its decision.")
            self.assessment = reason.strip()
        call = ToolCall(item.name, args)
        check_call(call, tools)
        self.pending = item.call_id
        self.seen_calls.add(item.call_id)
        if self.checkpoint_mode:
            self.checkpoint_frame = (observation.observation_id, observation.frames_jpeg[views[0][1]])
        else:
            self.context.append(message)
            self.context.extend(item.model_dump(mode="json", exclude_none=True) for item in response.output
                                if item.type in {"reasoning", "function_call"})
        self.event("response", {"id": response.id, "model": response.model, "call_id": item.call_id,
                                "reasoning_effort": REASONING_EFFORT})
        return call

    def result(self, result):
        if self.pending is None:
            raise StationError("There is no Responses function call awaiting a result.")
        if not self.checkpoint_mode:
            self.context.append({"type": "function_call_output", "call_id": self.pending,
                                 "output": json.dumps(asdict(result), allow_nan=False)})
        self.pending = None
