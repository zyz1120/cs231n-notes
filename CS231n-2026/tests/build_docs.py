"""把 markdown 文档转成能双击打开的网页。

为什么需要：.md 文件双击打开在记事本里全是 # 和 |，小白根本看不下去。
转成 HTML 后双击就能在浏览器里看排版好的版本。

跑法（在 CS231n-2026 目录下）：
    .venv/Scripts/python.exe tests/build_docs.py
"""

import os
import markdown

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{
    --ink: #1a1a1a;
    --sub: #5a6270;
    --line: #e3e6ea;
    --bg: #ffffff;
    --code-bg: #f5f6f8;
    --accent: #2f6fd0;
    --warn-bg: #fff8e6;
    --warn-line: #e8c26a;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0 20px 80px;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
    font-size: 16px;
    line-height: 1.85;
  }}
  .wrap {{ max-width: 860px; margin: 0 auto; }}
  h1 {{
    font-size: 30px; margin: 40px 0 8px; letter-spacing: -0.3px;
    padding-bottom: 14px; border-bottom: 3px solid var(--ink);
  }}
  h2 {{
    font-size: 23px; margin: 48px 0 12px; padding-left: 12px;
    border-left: 5px solid var(--accent);
  }}
  h3 {{ font-size: 18px; margin: 30px 0 8px; color: #24303f; }}
  p {{ margin: 12px 0; }}
  strong {{ color: #111; background: linear-gradient(transparent 62%, #ffe9a8 62%); }}
  a {{ color: var(--accent); }}
  hr {{ border: none; border-top: 1px solid var(--line); margin: 40px 0; }}
  code {{
    background: var(--code-bg); padding: 2px 6px; border-radius: 4px;
    font-family: "Cascadia Mono", Consolas, "Courier New", monospace;
    font-size: 14px; color: #b03060;
  }}
  pre {{
    background: #f7f8fa; border: 1px solid var(--line); border-radius: 8px;
    padding: 16px 18px; overflow-x: auto; line-height: 1.6;
  }}
  pre code {{
    background: none; padding: 0; color: #1f2933; font-size: 13.5px;
  }}
  table {{
    border-collapse: collapse; width: 100%; margin: 18px 0;
    font-size: 15px; box-shadow: 0 1px 3px rgba(0,0,0,.05);
  }}
  th, td {{
    border: 1px solid var(--line); padding: 9px 13px; text-align: left;
    vertical-align: top;
  }}
  th {{ background: #f2f4f7; font-weight: 600; }}
  tr:nth-child(even) td {{ background: #fafbfc; }}
  blockquote {{
    margin: 18px 0; padding: 14px 18px;
    background: var(--warn-bg); border-left: 4px solid var(--warn-line);
    border-radius: 0 6px 6px 0; color: #4a4020;
  }}
  blockquote p {{ margin: 6px 0; }}
  ul, ol {{ padding-left: 26px; }}
  li {{ margin: 7px 0; }}
  .topbar {{
    position: sticky; top: 0; z-index: 10; background: rgba(255,255,255,.94);
    backdrop-filter: blur(8px); border-bottom: 1px solid var(--line);
    padding: 10px 0; margin-bottom: 10px; font-size: 14px;
  }}
  .topbar a {{ text-decoration: none; margin-right: 18px; }}
</style>
</head>
<body>
<div class="topbar"><div class="wrap">
  <a href="讲解手册.html">讲解手册</a>
  <a href="使用说明.html">使用说明</a>
  <a href="目录.html">全部文件</a>
</div></div>
<div class="wrap">
{body}
</div>
</body>
</html>
"""

INDEX_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CS231n 2026 作业代码 - 目录</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 40px 20px 80px; background: #fff; color: #1a1a1a;
    font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
    font-size: 16px; line-height: 1.8;
  }}
  .wrap {{ max-width: 800px; margin: 0 auto; }}
  h1 {{ font-size: 28px; margin: 0 0 6px; }}
  .lead {{ color: #5a6270; margin: 0 0 32px; }}
  .card {{
    display: block; text-decoration: none; color: inherit;
    border: 1px solid #e3e6ea; border-radius: 10px;
    padding: 18px 22px; margin-bottom: 14px;
    transition: all .15s;
  }}
  .card:hover {{ border-color: #2f6fd0; box-shadow: 0 4px 16px rgba(47,111,208,.12); transform: translateY(-1px); }}
  .card h2 {{ font-size: 18px; margin: 0 0 4px; }}
  .card p {{ margin: 0; color: #5a6270; font-size: 14px; }}
  .tag {{
    display: inline-block; font-size: 12px; padding: 1px 8px;
    border-radius: 20px; background: #eef3fb; color: #2f6fd0;
    margin-left: 8px; vertical-align: middle;
  }}
  .big {{ background: #f6f9ff; border-color: #c9dcf7; }}
</style>
</head>
<body><div class="wrap">
<h1>CS231n 2026 作业</h1>
<p class="lead">代码已经全部写完了。先看讲解手册，再决定从哪道题开始写。</p>

<a class="card big" href="讲解手册.html">
  <h2>讲解手册<span class="tag">先看这个</span></h2>
  <p>每题「在干嘛 → 为什么这么写 → 哪里容易写错」，含 8 个易错坑和验证结果</p>
</a>

<a class="card" href="使用说明.html">
  <h2>使用说明</h2>
  <p>怎么跑、刷题顺序、数据集、常见问题</p>
</a>

<a class="card" href="a1/assignment1/knn.ipynb">
  <h2>作业1 第一题：kNN</h2>
  <p>建议从这里开始（浏览器打不开 .ipynb，要用下面的 Jupyter）</p>
</a>

<div class="card" style="background:#f6f9ff;border-color:#c9dcf7;cursor:default">
  <h2>启动 Jupyter<span class="tag">回文件夹里双击</span></h2>
  <p>回到 <b>CS231n-2026</b> 文件夹，双击 <b>start-jupyter.bat</b>，浏览器会自动打开题目本</p>
</div>
</div></body></html>
"""


def convert(src, dst, title):
    with open(src, encoding="utf-8") as f:
        text = f.read()
    html = markdown.markdown(
        text,
        extensions=["fenced_code", "tables", "toc", "sane_lists"],
    )
    with open(dst, "w", encoding="utf-8") as f:
        f.write(TEMPLATE.format(title=title, body=html))
    print("  生成 %s (%.0f KB)" % (os.path.basename(dst), os.path.getsize(dst) / 1024))


def main():
    print("正在生成网页版文档...")
    convert(os.path.join(BASE, "讲解手册.md"), os.path.join(BASE, "讲解手册.html"), "CS231n 作业讲解手册")
    convert(os.path.join(BASE, "README.md"), os.path.join(BASE, "使用说明.html"), "CS231n 作业使用说明")
    with open(os.path.join(BASE, "目录.html"), "w", encoding="utf-8") as f:
        f.write(INDEX_TEMPLATE)
    print("  生成 目录.html")
    print("完成，双击 目录.html 就能开始看。")


if __name__ == "__main__":
    main()
