"""Draw the CREMA-D common-checkpoint exposure figure in WPS Presentation.
Requires Windows, WPS Presentation and Python with pywin32.
Use: python draw_figure2.py OUTPUT_DIRECTORY
"""

import argparse
import json
from pathlib import Path

import win32com.client


INK = "#20343D"
MUTED = "#4D6069"
RULE = "#C0CDD0"
GREEN = "#1C685A"
FOCUS = "#86420F"
PERMANENT = "#255772"
WIDTH, HEIGHT = 720, 318
GRID_STEP = 36.5
GRID_Y = 146
ROW_STEP = 17
GRID_H = 14


def rgb(code):
    r, g, b = bytes.fromhex(code.lstrip("#"))
    return r | (g << 8) | (b << 16)


class Canvas:
    def __init__(self, slide):
        self.shapes = slide.Shapes

    def style(self, shape, fill, stroke, lw):
        shape.Shadow.Visible = 0
        face = shape.Fill
        if fill:
            face.Visible = -1
            face.Solid()
            face.ForeColor.RGB = rgb(fill)
        else:
            face.Visible = 0
        line = shape.Line
        if stroke:
            line.Visible = -1
            line.ForeColor.RGB = rgb(stroke)
            line.Weight = lw
        else:
            line.Visible = 0
        return shape

    def rect(self, x,y,w,h,fill=None,stroke=None,lw=1,round=False):
        return self.style(self.shapes.AddShape(5 if round else 1,x,y,w,h),fill,stroke,lw)

    def ellipse(self, x,y,w,h,fill=None,stroke=None,lw=1):
        return self.style(self.shapes.AddShape(9,x,y,w,h),fill,stroke,lw)

    def line(self,x1,y1,x2,y2,color="#334455",lw=1,dash=False,arrow=False):
        shape = self.shapes.AddLine(x1,y1,x2,y2)
        shape.Shadow.Visible = 0
        line = shape.Line
        line.ForeColor.RGB = rgb(color)
        line.Weight = lw
        if dash:
            line.DashStyle = 4
        if arrow:
            line.EndArrowheadStyle = 3
        return shape

    def text(self,x,y,w,h,txt,size=13,color="#173448",bold=False,align="left",
             font="Arial",valign="middle"):
        shape = self.shapes.AddTextbox(1,x,y,w,h)
        frame = shape.TextFrame
        frame.AutoSize = 0
        frame.WordWrap = 0
        frame.MarginLeft = frame.MarginRight = 0
        frame.MarginTop = frame.MarginBottom = 0
        frame.VerticalAnchor = {"top":1,"middle":3,"center":3,"bottom":4}[valign]
        t = frame.TextRange
        t.Text = str(txt).replace("\n","\r")
        tc = t.Font
        tc.Name = font
        tc.Size = size
        tc.Bold = -1 if bold else 0
        tc.Color.RGB = rgb(color)
        pf = t.ParagraphFormat
        pf.Alignment = {"left":1,"center":2,"right":3}[align]
        pf.SpaceBefore = 0
        pf.SpaceAfter = 0
        shape.Name = "Text - " + str(txt).replace("\n"," ")[:100]
        return shape

    def poly(self,points,fill=None,stroke=None,lw=1,close=True):
        vertices = list(points)
        if close and vertices[-1] != vertices[0]:
            vertices.append(vertices[0])
        start = vertices[0]
        # WPS inserts extra zero coordinates at the initial vertex. Building
        # in local coordinates makes those zeroes coincide with that vertex.
        ff = self.shapes.BuildFreeform(1,0,0)
        for x,y in vertices[1:]:
            # This WPS build serializes all three coordinate pairs even on a
            # straight segment. Equal control and end points keep it straight.
            xx, yy = x-start[0], y-start[1]
            ff.AddNodes(0,1,xx,yy,xx,yy,xx,yy)
        shape = ff.ConvertToShape()
        shape.IncrementLeft(start[0])
        shape.IncrementTop(start[1])
        return self.style(shape,fill,stroke,lw)

def _wave(c, wave, positions, x, y, w, h, color, bg, stroke=None, scale=None):
    """An editable min/max envelope of the measured audio, on one global scale."""
    if scale is None:
        scale = max(abs(v) for side in ("lo", "hi") for row in wave[side] for v in row)
    assert scale > 0
    c.rect(x, y, w, h, fill=bg, stroke=stroke, lw=.65)
    mid = y + h / 2
    c.line(x, mid, x + w, mid, color=color, lw=.4)
    top = [v for p in positions for v in wave["hi"][p]]
    bottom = [v for p in positions for v in wave["lo"][p]]
    dx = w / len(top)
    # Each input value is the extrema of one disjoint bin, not a waveform sample.
    points = []
    for i, v in enumerate(top):
        yi = mid - v / scale * h * .47
        points.extend(((x + i * dx, yi), (x + (i + 1) * dx, yi)))
    for i in reversed(range(len(bottom))):
        yi = mid - bottom[i] / scale * h * .47
        points.extend(((x + (i + 1) * dx, yi), (x + i * dx, yi)))
    c.poly(points, fill=color, lw=0)


def text(c, x, y, w, h, label, size, color=INK, bold=False, align="left"):
    return c.text(x, y, w, h, label, size, color, bold, align)


def heading(c, y, letter, title):
    text(c, 7, y, 15, 19, letter, 14, bold=True)
    text(c, 28, y, 355, 19, title, 14, bold=True)


def cell(c, x, y, w, h, state):
    face = ("#E2F0E9", "#C4CDD1", "#FFFFFF")[state]
    frame = c.rect(x, y, w, h, fill=face, stroke="#9BAEB2", lw=.48)
    if state == 0:
        c.ellipse(x+w/2-2, y+h/2-2, 4, 4, fill=GREEN)
    elif state == 2:
        for delta in range(5, int(w+h), 5):
            left, right = max(0, delta-h), min(w, delta)
            if left < right:
                c.line(x+left, y+delta-left, x+right, y+delta-right, color="#657881", lw=.65)
    return frame


def waveform_panel(c, data):
    heading(c, 2, "A", "Original recording")
    text(c, 500, 2, 212, 19, "CREMA-D  /  "+data["record"], 11, MUTED, align="right")
    detail = data["selected_segment"]
    assert (data["record"], detail["position"]) == ("T00001", 3)
    peak = max(abs(v) for row in data["wave"]["lo"] + data["wave"]["hi"] for v in row)
    left, width = 47, 81.5
    for j in range(8):
        x = left+j*width
        _wave(c, data["wave"], [j], x, 29, width, 31, GREEN, "#FFFFFF", RULE, peak)
        text(c, x, 61, width, 14, str(j+1), 10.8, FOCUS if j==2 else MUTED, j==2, "center")
    text(c, 4, 61, 43, 14, "Segment", 10, MUTED)
    c.rect(left+2*width, 29, width, 31, stroke=FOCUS, lw=1.15)
    t0, t1 = [i/detail["sample_rate_hz"] for i in detail["sample_range_half_open"]]
    text(c, left+2.5*width-55, 15, 110, 13, f"{t0:.3f}–{t1:.3f} s", 10.7, FOCUS, True, "center")


def grids(c, data):
    heading(c, 85, "B", "Segment visibility by epoch")
    for x, label, state, w in ((377,"Visible",0,53), (453,"Base gap",1,67), (548,"Additional deletion",2,137)):
        cell(c, x, 90, 14, 10, state)
        text(c, x+19, 85, w, 19, label, 10.8, MUTED)
    for arm,x,title,accent in (("B0",47,"Permanent gap (B0)",PERMANENT), ("M0",408,"Redrawn gap (M0)",GREEN)):
        end = x+8*GRID_STEP-2
        text(c, x, 106, 165, 18, title, 13, accent, True)
        text(c, end-112, 107, 112, 17, f"Selected epoch {data['selected'][arm]}",10.3,MUTED,align="right")
        text(c, x-40, 130, 32, 13, "Epoch",10.2,MUTED,align="right")
        for j in range(8):
            text(c, x+j*GRID_STEP,130,GRID_STEP-2,13,str(j+1),11,FOCUS if j==2 else MUTED,j==2,"center")
        for e,row in enumerate(data["states"][arm]):
            y = GRID_Y+e*ROW_STEP
            assert sorted(row) == [0,0,0,0,1,1,1,2]
            text(c,x-37,y,30,GRID_H,str(e+1),10.8,MUTED,align="right")
            for j,state in enumerate(row):
                mark = cell(c,x+j*GRID_STEP,y,GRID_STEP-2,GRID_H,state)
                mark.Name = f"{arm}_epoch{e+1}_position{j+1}_state{state}"
        c.rect(x+2*GRID_STEP-1,GRID_Y-1,GRID_STEP,2*ROW_STEP+GRID_H+2,stroke=FOCUS,lw=1.1)


def counts_panel(c, data):
    heading(c,201,"C","Times each segment was presented")
    totals = [sum(data["counts"][arm]) for arm in ("B0","M0")]
    assert totals == [12,12]
    text(c, 390,202,321,17, "Epochs 1–3  /  12 presentations per policy",10.7,MUTED,align="right")
    for arm,x in (("B0",47),("M0",408)):
        counts = data["counts"][arm]
        base = 271
        c.line(x,base,x+8*GRID_STEP-2,base,"#91A4A9",.65)
        for j,n in enumerate(counts):
            center = x + (j+.5)*GRID_STEP-1
            shade = FOCUS if j==2 else GREEN
            h = n*8
            if n:
                bar = c.rect(center-7,base-h,14,h,fill=shade)
                bar.Name = f"{arm}_bar_position{j+1}_count{n}"
            text(c, center-15,base-h-15,30,14,str(n),11.5,shade if j==2 else INK,True,"center")
            text(c, center-12,273,24,14,str(j+1),10.7,FOCUS if j==2 else MUTED,j==2,"center")
        distinct = sum(n>0 for n in counts)
        text(c,x,293,8*GRID_STEP-2,17,f"{distinct} of 8 positions covered",13,INK,True,"center")
    text(c, 4,273,42,14,"Segment",10,MUTED)


def draw(replay_path, out):
    out.mkdir(parents=True, exist_ok=True)
    files = [out / filename for filename in ("Figure2_WPS.pptx", "fig2_training_exposure.pdf", "fig2.png")]
    if any(file.exists() for file in files):
        raise FileExistsError("Choose an empty output directory.")
    data = json.loads(replay_path.read_text(encoding="utf-8-sig"))
    assert data["seed"] == 20260929 and data["selected"] == {"B0": 24, "M0": 3}
    horizon = min(data["selected"].values())
    for arm, rows in data["states"].items():
        archived_counts = [sum(row[j] == 0 for row in rows) for j in range(8)]
        assert data["counts"][arm] == archived_counts
        rows = rows[:horizon]
        data["states"][arm] = rows
        data["counts"][arm] = [sum(row[j] == 0 for row in rows) for j in range(8)]
    assert data["counts"] == {"B0": [2, 3, 0, 0, 0, 3, 3, 1], "M0": [2, 3, 2, 1, 0, 0, 2, 2]}
    app = win32com.client.DispatchEx("KWPP.Application")
    pres = app.Presentations.Add(False)
    try:
        pres.PageSetup.SlideWidth, pres.PageSetup.SlideHeight = WIDTH,HEIGHT
        slide = pres.Slides.Add(1,12)
        slide.FollowMasterBackground=0
        slide.Background.Fill.Solid()
        slide.Background.Fill.ForeColor.RGB=rgb("#FFFFFF")
        c=Canvas(slide)
        waveform_panel(c,data)
        c.line(7,80,712,80,RULE,.6)
        grids(c,data)
        c.line(7,198,712,198,RULE,.6)
        counts_panel(c,data)
        pres.SaveAs(str(out/"Figure2_WPS.pptx"),24)
        slide.Export(str(out/"fig2.png"), "PNG", WIDTH*4, HEIGHT*4)
        pres.SaveAs(str(out/"fig2_training_exposure.pdf"),32)
        print(f"One editable WPS slide: {slide.Shapes.Count} elements.")
    finally:
        pres.Saved=True
        pres.Close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--replay",type=Path,default=Path(__file__).with_name("example.json"))
    args=parser.parse_args()
    draw(args.replay.resolve(), args.output.resolve())
