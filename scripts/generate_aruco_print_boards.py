"""Print-only ArUco boards explicitly requested by the owner; no Studio changes.

Host Python: python3 scripts/generate_aruco_print_boards.py
Requires locally installed OpenCV ArUco and ReportLab. No downloaded assets.
"""
import argparse
import json
from pathlib import Path


def generate(folder):
    import cv2
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    folder=Path(folder)
    if any((folder/f'transparent3d_aruco_{paper}{suffix}').exists()
           for paper in ('A3','A2') for suffix in ('.pdf','_layout.json')):
        raise ValueError('Bảng/layout đã có. Dùng lại bản đã đo hoặc chọn --out-dir mới để không ghi đè hiệu chuẩn.')
    folder.mkdir(parents=True,exist_ok=True)
    fonts=Path('/usr/share/fonts/truetype/dejavu')
    for label,name in [('BoardRegular','DejaVuSans.ttf'),('BoardBold','DejaVuSans-Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(label,str(fonts/name)))
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    patterns=[]
    for marker_id in range(8):
        if hasattr(cv2.aruco,'generateImageMarker'):
            raster=cv2.aruco.generateImageMarker(dictionary,marker_id,60,borderBits=1)
        else:raster=cv2.aruco.drawMarker(dictionary,marker_id,60,borderBits=1)
        patterns.append((raster[5::10,5::10]>0).astype(int).tolist())

    for name,width,height,marker,pitch,diameter in [('A3',297,420,60,100,120),('A2',420,594,90,150,180)]:
        pdf=folder/f'transparent3d_aruco_{name}.pdf'
        c=canvas.Canvas(str(pdf),pagesize=(width*mm,height*mm),invariant=1,pageCompression=1)
        c.setTitle(f'Transparent3D ArUco {name} - DICT_4X4_50 - IDs 0 to 7')
        c.setAuthor('Transparent3D');c.setSubject('Print at 100 percent; dimensions and board coordinates are in millimetres')
        cx,cy=width/2,height/2;extent=2*pitch+marker;left=cx-extent/2;top=cy-extent/2
        scale=marker/60

        def text(y,value,size=10,bold=False,grey=0):
            c.setFillGray(grey);c.setFont('BoardBold' if bold else 'BoardRegular',size*scale)
            c.drawCentredString(cx*mm,(height-y)*mm,value)

        text(19*scale,'TRANSPARENT3D · ArUco',18,True)
        text(29*scale,f'{name} · {width} × {height} mm · DICT_4X4_50 · ID 0-7',11)
        text(38*scale,'In 100% / Actual size · Tắt Fit to page',10)
        layout=[];marker_id=0
        for row in range(3):
            for column in range(3):
                if (row,column)==(1,1):continue
                x,y=left+column*pitch,top+row*pitch;bits=patterns[marker_id];cell=marker/6
                c.setFillGray(0);c.rect(x*mm,(height-y-marker)*mm,marker*mm,marker*mm,fill=1,stroke=0)
                for i in range(6):
                    for j in range(6):
                        if bits[i][j]:
                            c.setFillGray(1);c.rect((x+j*cell)*mm,(height-y-(i+1)*cell)*mm,cell*mm,cell*mm,fill=1,stroke=0)
                c.setFillGray(.35);c.setFont('BoardRegular',7.5*scale)
                c.drawCentredString((x+marker/2)*mm,(height-y-marker-5*scale)*mm,f'ID {marker_id}')
                corners=[[x,y],[x+marker,y],[x+marker,y+marker],[x,y+marker]]
                layout.append(dict(id=marker_id,marker_side_mm=marker,sheet_corners_top_left_mm=corners,
                    world_corners_mm=[[a-cx,cy-b,0.] for a,b in corners]))
                marker_id+=1

        c.setStrokeGray(.65);c.setLineWidth(.4);c.setDash(2*scale,3*scale)
        c.circle(cx*mm,(height-cy)*mm,diameter/2*mm,stroke=1,fill=0);c.setDash()
        c.setLineWidth(.4);c.setStrokeGray(.5)
        c.line((cx-2*scale)*mm,(height-cy)*mm,(cx+2*scale)*mm,(height-cy)*mm)
        c.line(cx*mm,(height-cy-2*scale)*mm,cx*mm,(height-cy+2*scale)*mm)
        text(height-56*scale,f'8 marker {marker} × {marker} mm · Vùng đặt vật Ø{diameter} mm',10)
        text(height-47*scale,'Dán phẳng trên tấm cứng; cố định trước khi chọn tâm và thu nền.',9)
        bar=100;c.setStrokeGray(0);c.setLineWidth(.8)
        c.line((cx-bar/2)*mm,30*scale*mm,(cx+bar/2)*mm,30*scale*mm)
        for x in (cx-bar/2,cx+bar/2):c.line(x*mm,28*scale*mm,x*mm,32*scale*mm)
        text(height-20*scale,'Thước kiểm tra sau in: đoạn trên phải đúng 100 mm.',9)
        text(height-10*scale,'Pose đa marker · Studio: --config configs/geotrans_aruco.yaml',7.5,grey=.3)
        c.showPage();c.save()
        metadata=dict(schema='transparent3d_print_aruco_v1',paper=name,page_mm=[width,height],
            dictionary='DICT_4X4_50',border_bits=1,object_circle_diameter_mm=diameter,
            print_scale_percent=100,world_frame='Origin at page centre; x right; y up; z out of printed face; mm',
            corner_order='top_left, top_right, bottom_right, bottom_left as printed',
            pose_decoder_integrated_in_studio=True,markers=layout)
        (folder/f'transparent3d_aruco_{name}_layout.json').write_text(json.dumps(metadata,indent=2)+'\n')
        print(pdf)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',default='outputs/diagnostics/print_aruco')
    generate(parser.parse_args().out_dir)
