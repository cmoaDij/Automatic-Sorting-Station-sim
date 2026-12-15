"""Make a full-size A4 check sheet for the arm-side plate corner."""
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas

def make(path):
    c=Canvas(path,pagesize=A4)
    c.setTitle("D415 1 to 1 fit check")
    c.scale(mm,mm)
    def text(x,y,value,size=3.6):
        c.setFont("Helvetica",size)
        c.drawString(x,y,value)
    text(17,277,"D415    /    Arm-side plate fit check",6)
    text(17,265,"Print on A4 at actual size (100%). Disable scaling. Check both rulers first.")
    text(17,258,"Use the top and right trim lines as the scanner-end and outer edges of the plate.")
    text(17,251,"Open the four bold circles and compare them to the real holes. Do not drill from this sheet.")
    x,y=170,225
    c.setLineWidth(.24)
    c.line(x-137,y,x,y)
    c.line(x,y-137,x,y)
    text(36,228,"Scanner end    /    +X edge")
    c.saveState()
    c.translate(x+6,y-115)
    c.rotate(90)
    text(0,0,"Outer edge    /    -Y")
    c.restoreState()
    c.setDash(2,1)
    c.roundRect(x-98.5,y-98.5,70,70,4)
    c.setDash()
    for i in range(5):
        for j in range(5):
            u,v=x-13.5-i*25,y-13.5-j*25
            used=i in [1,3] and j in [1,3]
            c.setLineWidth(.4 if used else .13)
            c.circle(u,v,3.5 if used else 1.1)
            if used:
                c.setLineWidth(.14)
                c.line(u-5,v,u+5,v)
                c.line(u,v-5,u,v+5)
    c.line(x-67.5,y-63.5,x-59.5,y-63.5)
    c.line(x-63.5,y-67.5,x-63.5,y-59.5)
    text(37,76,"Four mounting holes on 50 x 50 mm centers. Dashed line is the 70 mm base.")
    text(37,69,"The post is centered 63.5 mm in from both edges. Verify threads and depth separately.")
    c.setLineWidth(.22)
    c.line(20,100,20,200)
    c.line(50,40,150,40)
    for i in range(11):
        a=100+10*i
        c.line(18,a,22,a)
        c.line(a-50,38,a-50,42)
    text(50,29,"100 mm horizontal check")
    c.translate(16,113)
    c.rotate(90)
    text(0,0,"100 mm vertical check")
    c.showPage()
    c.save()

if __name__=="__main__":
    make(sys.argv[1])
