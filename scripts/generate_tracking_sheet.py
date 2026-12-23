"""Create a dimensioned A4 texture sheet for the existing ORB background tracker.

Custom binary textures, without a marker dictionary or encoded pose/IDs. Rendering
uses ReportLab (available in the host Python); the application needs no new library.
"""
import argparse
from pathlib import Path
import random


def patterns(seed=20261222):
    rng=random.Random(seed);tiles=[]
    for _ in range(8):
        # Equal ink density; distinct, asymmetric local corner arrangements.
        while True:
            bits=[0]*32+[1]*32;rng.shuffle(bits)
            if all(sum(a!=b for a,b in zip(bits,previous))>=24 for previous in tiles):break
        tiles.append(bits)
    return tiles


def generate(output):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    fontroot=Path('/usr/share/fonts/truetype/dejavu')
    pdfmetrics.registerFont(TTFont('SheetRegular',str(fontroot/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('SheetBold',str(fontroot/'DejaVuSans-Bold.ttf')))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    c=canvas.Canvas(str(output),pagesize=A4,pageCompression=1,invariant=1)
    c.setTitle('Transparent3D - Bảng hoa văn hỗ trợ tracking - A4')
    c.setAuthor('Transparent3D');c.setSubject('Custom ORB texture sheet; 8 x 40 mm tiles; no marker decoder')
    height=A4[1]

    def text(x,y,value,size=9,bold=False,grey=0):
        c.setFillGray(grey);c.setFont('SheetBold' if bold else 'SheetRegular',size)
        c.drawCentredString(x*mm,height-y*mm,value)

    text(105,18,'TRANSPARENT3D',17,True)
    text(105,26,'BẢNG HOA VĂN HỖ TRỢ TRACKING',11,True)
    text(105,34,'A4 · In 100% / Actual size · Tắt Fit to page',9)

    tiles=iter(patterns());index=0
    for row in range(3):
        for column in range(3):
            if (row,column)==(1,1):continue
            index+=1;bits=next(tiles);x=10+75*column;y=50+75*row
            c.setFillGray(0);c.rect(x*mm,height-(y+40)*mm,40*mm,40*mm,stroke=0,fill=1)
            # Six-millimetre black frame around an eight-by-eight texture.
            cell=3.5
            for i,white in enumerate(bits):
                if white:
                    cx=x+6+(i%8)*cell;cy=y+6+(i//8)*cell
                    c.setFillGray(1);c.rect(cx*mm,height-(cy+cell)*mm,cell*mm,cell*mm,stroke=0,fill=1)
            text(x+20,y+44,f'P{index:02d}',6.5,grey=.45)

    c.setStrokeGray(.65);c.setLineWidth(.35);c.setDash(2,3)
    c.circle(105*mm,height-145*mm,50*mm,stroke=1,fill=0);c.setDash()
    # A small removable/coverable visual reference for the empty-table centre.
    c.setStrokeGray(.5);c.setLineWidth(.4)
    c.line(103.5*mm,height-145*mm,106.5*mm,height-145*mm)
    c.line(105*mm,height-143.5*mm,105*mm,height-146.5*mm)
    text(105,254,'8 ô hoa văn 40 × 40 mm · Vòng giữa Ø100 mm',8.5)
    text(105,261,'Dán phẳng, cố định trước khi chọn tâm và thu nền.',8.5)
    c.setStrokeGray(0);c.setLineWidth(.7)
    c.line(80*mm,height-273*mm,130*mm,height-273*mm)
    for x in (80,130):c.line(x*mm,height-271*mm,x*mm,height-275*mm)
    text(105,282,'Đo đoạn này: phải đúng 50 mm sau khi in.',8)
    text(105,291,'Hoa văn tự sinh cho ORB · P01-P08 là nhãn in, chưa phải ID được phần mềm giải mã.',6.5,grey=.3)
    c.showPage();c.save()
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='outputs/diagnostics/print_tracking/transparent3d_tracking_A4.pdf')
    args=parser.parse_args();print(generate(args.out))
