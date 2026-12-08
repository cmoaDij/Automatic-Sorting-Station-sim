"""Isaac Sim runtime for the automatic sorting station."""


def close_app(app, status):
    if app is None:
        return
    try:
        # Kit can terminate the process during close(), before Python returns the exit code.
        if status:
            from omni.kit.app import get_app

            get_app().post_quit(status)
    finally:
        app.close(wait_for_replicator=False)
