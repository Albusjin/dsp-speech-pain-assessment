"""Offline reading copy with inline figures. Optional dependency Markdown 3.8.2."""
import base64
import re
from pathlib import Path

from markdown import markdown

SOURCE = Path("docs/FUSION_REPORT.md")
ROOT = Path("outputs/fusion-v10")
STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#eef3f5;color:#19354b;font:17px/1.9 "Microsoft YaHei",sans-serif}
main{max-width:1040px;margin:38px auto;background:white;padding:6% 7%;border-top:7px solid #00796c}
header{display:flex;justify-content:space-between;font:bold 13px/1.4 Arial;letter-spacing:2px;color:#00796c}
h1{font-size:2em;line-height:1.52;letter-spacing:.02em;margin-top:1.3em}
h1+p,figcaption,small{font-size:.85em;color:#566f80}
h2{margin-top:2em;line-height:1.5;font-size:1.42em;padding-top:1em;border-top:1px solid #c4d6db}
h3{color:#00796c;margin:1.55em 0 .4em;font-size:1.1em}
p{text-align:justify;margin:.8em 0}
strong{color:#00675d}
a{color:#00675d;text-underline-offset:.2em}
img{width:100%;height:auto;display:block}
section{overflow:auto}
table{width:100%;font-size:.86em;border-collapse:collapse;margin:1.2em 0 .25em}
th{background:#20485b;color:white}
td,th{padding:.55em .85em;text-align:left;vertical-align:top}
tr:nth-child(even){background:#ecf4f5}
table tr{border-bottom:1px solid #cddfe4}
nav{font-size:.9em;background:#f2f7f7;padding:1em 1.4em;margin-top:2em}
nav a{display:block;text-decoration:none;padding:.12em 0}
@media(max-width:660px){body{font-size:15px}main{padding:6%;margin:0}h1{font-size:1.55em}table{min-width:550px}}
@page{size:A4;margin:17mm}
@media print{body{font-size:10.5pt;background:white}main{margin:0;padding:0;border:none}nav{display:none}
h1,h2,h3,section,img{break-after:avoid}img,section,table,tr{break-inside:avoid}
p{orphans:3;widows:3}*{print-color-adjust:exact}}
"""


def inline(match):
    path = SOURCE.parent/match[1]
    assert path.suffix == ".png" and path.is_file()
    return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"'


def main():
    source = SOURCE.read_text(encoding="utf-8")
    page = markdown(source, extensions=["tables", "toc"], extension_configs={"toc": {"permalink": False}})
    page = re.sub(r'src="([^"]+)"', inline, page)
    page = re.sub(r'<h2 id="[^"]*">([^<]*)</h2>', r'<h2>\1</h2>', page)
    links = []
    for i, name in enumerate(re.findall(r"<h2>([^<]+)</h2>", page)):
        page = page.replace(f"<h2>{name}</h2>", f'<h2 id="sec{i}">{name}</h2>')
        links.append(f'<a href="#sec{i}">{name}</a>')
    page = page.replace('<h2 id="sec1">', '<nav>'+''.join(links[1:])+'</nav><h2 id="sec1">')
    page = page.replace("<table>", "<section><table>").replace("</table>", "</table></section>")
    page = re.sub(r"<p>((?:图|表) [0-9]+　.*?)</p>", r"<figcaption>\1</figcaption>", page)
    page = re.sub(r'<a href="(?!#)[^"]+">([^<]+)</a>', r'\1', page)
    doc = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width, initial-scale=1">'
           '<title>语音疼痛等级识别与混杂因素研究</title><style>'+STYLE+'</style>'
           '<main><header><span>DIGITAL SIGNAL PROCESSING</span><span>TAME　/　10</span></header>'
           +page+'</main></html>')
    assert 'src="figures/' not in doc and len(links) >= 9
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/"FUSION_REPORT.html").write_text(doc, encoding="utf8")


if __name__ == "__main__":
    main()
