"""Export the report to a self-contained Word package and validate it."""
from pathlib import Path
import ast
import re
import zipfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape, quoteattr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs/report_final_es.md"
OUT = ROOT / "docs/report_final_es.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"
DECL = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
C = "4A5D16"
rels = []
media = {}
figures = ["report_fig1_arquitectura_es.png","report_fig2_pipeline_entrenamiento_es.png","report_fig3_resultados_es.png","report_fig4_despliegue_es.png"]

def rel(kind, target, external=False):
    rid = f"rId{len(rels)+1}"
    rels.append(f'<Relationship Id="{rid}" Type="{R}/{kind}" Target={quoteattr(target)}' + (' TargetMode="External"' if external else '') + '/>')
    return rid

head = rel("header", "header1.xml")
foot = rel("footer", "footer1.xml")
rel("styles", "styles.xml")

def run(s, bold=False, italic=False, color=None, size=None):
    props = ('<w:b/>' if bold else '') + ('<w:i/>' if italic else '') + (f'<w:color w:val="{color}"/>' if color else '') + (f'<w:sz w:val="{size}"/>' if size else '')
    return f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{escape(s)}</w:t></w:r>'

def inline(s, bold=False, italic=False, color=None, size=None):
    chunks = re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*|https?://[^\s]+)', s)
    res = []
    for c in chunks:
        if not c: continue
        if c.startswith("http"):
            rid = rel("hyperlink",c,True)
            res.append(f'<w:hyperlink r:id="{rid}"><w:r><w:rPr><w:color w:val="111111"/><w:u w:val="single"/></w:rPr><w:t>{escape(c)}</w:t></w:r></w:hyperlink>')
        elif c.startswith("**"): res.append(run(c[2:-2],True,italic,color,size))
        elif c.startswith("*"): res.append(run(c[1:-1],bold,True,color,size))
        else: res.append(run(c,bold,italic,color,size))
    return "".join(res)

def para(s, style="Normal", extra="", **kwargs):
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{extra}</w:pPr>{inline(s,**kwargs)}</w:p>'

def pagebreak():
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'

def table(rows):
    n=len(rows[0])
    weights={5:[1.17,.88,.78,.67,1.1],6:[1.05,.85,1.0,1.03,1.7,.87],8:[1.56,1.30,.76,.80,.78,.76,.78,.80]}[n]
    widths=[int(10224*w/sum(weights)) for w in weights];widths[-1]+=10224-sum(widths)
    borders="".join(f'<w:{k} w:val="single" w:sz="4" w:color="D4D4D4"/>' for k in ["top","left","bottom","right","insideH","insideV"])
    s=f'<w:tbl><w:tblPr><w:tblW w:w="10224" w:type="dxa"/><w:tblBorders>{borders}</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="38" w:type="dxa"/><w:left w:w="54" w:type="dxa"/><w:bottom w:w="38" w:type="dxa"/><w:right w:w="54" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
    s+="".join(f'<w:gridCol w:w="{w}"/>' for w in widths)+"</w:tblGrid>"
    for i,row in enumerate(rows):
        assert len(row)==n
        fill="111111" if i==0 else ("F5F5F5" if i%2 else "FFFFFF")
        s+='<w:tr><w:trPr><w:cantSplit/>'+('<w:tblHeader/>' if i==0 else '')+'</w:trPr>'
        for j,c in enumerate(row):
            align='<w:jc w:val="right"/>' if re.fullmatch(r'[\d,. /—×MK B]+',c) and i else ''
            s+=f'<w:tc><w:tcPr><w:tcW w:w="{widths[j]}" w:type="dxa"/><w:shd w:val="clear" w:fill="{fill}"/><w:vAlign w:val="center"/></w:tcPr>'+para(c,"TableText",align,bold=i==0,color="FFFFFF" if i==0 else "111111")+'</w:tc>'
        s+='</w:tr>'
    return s+'</w:tbl>'

def figure(n):
    filename=figures[n-1]
    path=ROOT/"outputs"/"figures"/filename
    with Image.open(path) as im: width,height=im.size
    cx=int(6.4*914400);cy=round(cx*height/width)
    target=f"media/figure{n}.png";media["word/"+target]=path.read_bytes()
    rid=rel("image",target)
    print(f"Figura {n}: {width} × {height} px; 6.4 × {cy/914400:.3f} pulgadas")
    return f'''<w:p><w:pPr><w:keepNext/><w:spacing w:after="50"/><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="Figura {n}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr><a:graphic><a:graphicData uri="{PIC}"><pic:pic><pic:nvPicPr><pic:cNvPr id="{n}" name="Figura {n}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'''

def style(id,name,size,color="111111",bold=False,italic=False,space=80,before=0,extra=""):
    prefix, suffix = extra, ""
    for tag in ("ind","jc","outlineLvl"):
        match=re.search(fr'<w:{tag}[^>]*/>',prefix)
        if match: prefix=prefix.replace(match[0],"");suffix+=match[0]
    b_attr = f' w:before="{before}"' if before else ''
    return f'<w:style w:type="paragraph" w:styleId="{id}"><w:name w:val="{name}"/><w:pPr>{prefix}<w:spacing{b_attr} w:after="{space}" w:line="235" w:lineRule="auto"/>{suffix}</w:pPr><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:sz w:val="{size}"/><w:color w:val="{color}"/>{("<w:b/>" if bold else "")}{("<w:i/>" if italic else "")}</w:rPr></w:style>'

styles=DECL+f'<w:styles xmlns:w="{W}">'+style("Normal","Normal",20,space=75)+style("Title","Title",34,"000000",True,space=110)+style("Heading1","heading 1",26,"000000",True,space=100,before=120,extra=f'<w:keepNext/><w:outlineLvl w:val="0"/><w:pBdr><w:bottom w:val="single" w:sz="5" w:space="4" w:color="D4D4D4"/></w:pBdr>')+style("Heading2","heading 2",22,"000000",True,space=60,before=90,extra='<w:keepNext/><w:outlineLvl w:val="1"/>')+style("Caption","Caption",18,"555555",italic=True,space=90,extra='<w:jc w:val="center"/>')+style("TableText","Table Text",16,space=0)+style("Callout","Callout",19,space=100,extra=f'<w:pBdr><w:left w:val="single" w:sz="24" w:space="7" w:color="{C}"/></w:pBdr><w:shd w:val="clear" w:fill="EEF2E2"/><w:ind w:left="140" w:right="100"/>')+'</w:styles>'
lines=MD.read_text().splitlines()
body=[];i=0
while i<len(lines):
    s=lines[i].strip();i+=1
    if not s:continue
    if s.startswith("|"):
        rows=[]
        for ln in [s]:
            rows.append([c.strip() for c in ln.strip("|").split("|")])
        while i<len(lines) and lines[i].startswith("|"):
            cells=[c.strip() for c in lines[i].strip("|").split("|")];i+=1
            if all(re.fullmatch(r'[:\-]+',c) for c in cells):continue
            rows.append(cells)
        body.append(table(rows));continue
    if s.startswith("# "): body.append(para(s[2:],"Title"));continue
    if s.startswith("## "):
        body.append(para(s[3:],"Heading1"));continue
    if s.startswith("### "):
        body.append(para(s[4:],"Heading2"));continue
    if s.startswith("> "):
        boxprops=f'<w:pBdr><w:left w:val="single" w:sz="24" w:space="7" w:color="{C}"/></w:pBdr><w:shd w:val="clear" w:fill="EEF2E2"/><w:ind w:left="140" w:right="100"/>'
        body.append(para(s[2:],"Callout",boxprops));continue
    m=re.match(r'\*\*Figura ([1234])\.\*\*',s)
    if m:
        n=int(m[1])
        body.extend([figure(n),para(s,"Caption")]);continue
    extra='<w:keepNext/>' if s.startswith("**Tabla ") else ''
    body.append(para(s,extra=extra))
section=f'<w:sectPr><w:headerReference w:type="default" r:id="{head}"/><w:footerReference w:type="default" r:id="{foot}"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1008" w:right="1008" w:bottom="1008" w:left="1008" w:header="420" w:footer="420" w:gutter="0"/></w:sectPr>'
doc=DECL+f'<w:document xmlns:w="{W}" xmlns:r="{R}" xmlns:wp="{WP}" xmlns:a="{A}" xmlns:pic="{PIC}"><w:body>'+''.join(body)+section+'</w:body></w:document>'
def relationship_xml(content):
    return DECL+f'<Relationships xmlns="{PKG}">'+''.join(content)+'</Relationships>'
types=DECL+f'<Types xmlns="{CT}">'+''.join(f'<Default Extension="{ext}" ContentType="{mime}"/>' for ext,mime in [('rels','application/vnd.openxmlformats-package.relationships+xml'),('xml','application/xml'),('png','image/png')])+''.join(f'<Override PartName="/word/{f}" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.{t}+xml"/>' for f,t in [('document.xml','document.main'),('styles.xml','styles'),('header1.xml','header'),('footer1.xml','footer')])+'</Types>'
header=DECL+f'<w:hdr xmlns:w="{W}">'+para("Reply Transformer · Maestría en Ciencia de Datos · UP",color="555555",size=17)+'</w:hdr>'
footer=DECL+f'<w:ftr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="right"/></w:pPr>{run("Página ",color="555555",size=17)}<w:fldSimple w:instr="PAGE"><w:r><w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>'
with zipfile.ZipFile(OUT,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for name,data in {"[Content_Types].xml":types,"_rels/.rels":relationship_xml([f'<Relationship Id="rId1" Type="{R}/officeDocument" Target="word/document.xml"/>']),"word/document.xml":doc,"word/styles.xml":styles,"word/_rels/document.xml.rels":relationship_xml(rels),"word/header1.xml":header,"word/footer1.xml":footer,**media}.items():
        z.writestr(name,data)
with zipfile.ZipFile(OUT) as z:
    assert z.testzip() is None
    parts={n:ET.fromstring(z.read(n)) for n in z.namelist() if n.endswith((".xml",".rels"))}
    print(f"XML y relaciones válidas: {len(parts)}/{len(parts)}")
    assert not parts["word/styles.xml"].find(f'.//{{{W}}}style[@{{{W}}}styleId="Title"]').findall(f".//{{{W}}}pBdr")
    print("Estilo de título sin bordes: OK")
    for sid in ("Title","Heading1","Heading2"):
        clr=parts["word/styles.xml"].find(f'.//{{{W}}}style[@{{{W}}}styleId="{sid}"]//{{{W}}}color')
        assert clr is not None and clr.attrib[f"{{{W}}}val"]=="000000",(sid,clr)
    callout=parts["word/styles.xml"].find(f'.//{{{W}}}style[@{{{W}}}styleId="Callout"]')
    assert callout.find(f'.//{{{W}}}shd').attrib[f"{{{W}}}fill"]=="EEF2E2"
    assert callout.find(f'.//{{{W}}}left').attrib[f"{{{W}}}color"]=="4A5D16"
    print("Títulos en negro y resaltado verde en Callout: OK")
    assert {e.attrib["Extension"] for e in parts["[Content_Types].xml"] if "Extension" in e.attrib}=={"png","rels","xml"}
    rel_map={e.attrib["Id"]:e.attrib for e in parts["word/_rels/document.xml.rels"]}
    for rr in rel_map.values():
        if rr.get("TargetMode")=="External":assert rr["Target"].startswith("https://")
        else: assert "word/"+rr["Target"] in z.namelist()
    tree=parts["word/document.xml"]
    links=tree.findall(f".//{{{W}}}hyperlink")
    assert len(links)>=14
    assert all(rel_map[x.attrib[f"{{{R}}}id"]]["TargetMode"]=="External" for x in links)
    assert any(rel_map[x.attrib[f"{{{R}}}id"]]["Target"]=="https://reply-transformer.vercel.app/" for x in links)
    imgs=tree.findall(f".//{{{A}}}blip")
    assert len(imgs)==4 and all("word/"+rel_map[x.attrib[f"{{{R}}}embed"]]["Target"] in media for x in imgs)
    for ppr in tree.findall(f".//{{{W}}}pPr"):
        tags=[c.tag.split("}")[-1] for c in ppr]
        if "keepNext" in tags and "jc" in tags:
            assert tags.index("keepNext") < tags.index("spacing") < tags.index("jc"), tags
    print(f"Imágenes incorporadas y resueltas: {len(imgs)}/4; orden pPr imágenes OK; hipervínculos externos: {len(links)}; tipos PNG/RELS/XML: OK")
    extracted=" ".join(e.text or "" for e in tree.iter(f"{{{W}}}t"))
patterns=r'```|\.(?:py|jsonl?|pt|tsx|md|html)(?![a-zA-Z])|ModernDecoder|ByteBPE|forward_cached|alpha_nll|F\.silu|midtrain4p4b_sft|final_scratch_dpo|qwen25_1p5b_lora|step9-v3|DEMO_PASSWORD|(?:private|backend|web|src|scripts|configs)/|\bdef |\bimport |torch\.|<[A-Za-z][^>]*>'
labels="\n".join(n.value for n in ast.walk(ast.parse((ROOT/"scripts/build_final_report_assets.py").read_text())) if isinstance(n,ast.Constant) and isinstance(n.value,str))
for name,content in [("Markdown",MD.read_text()),("Texto DOCX",extracted),("Literales de figuras",labels)]:
    matches=re.findall(patterns,content)
    print(f"Lint sin código · {name}: {len(matches)} coincidencias")
    assert not matches,matches
print(f"Exportación validada: {OUT} ({OUT.stat().st_size:,} bytes)")
