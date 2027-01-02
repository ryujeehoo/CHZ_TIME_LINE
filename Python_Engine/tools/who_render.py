# -*- coding: utf-8 -*-
"""
who.py 가 모은 것을 한 장짜리 HTML 로 그립니다.

색에 뜻을 담습니다 (주인장 취향 - 파스텔, 테두리 없이, 색마다 뜻, 포인트 하나):

  파랑   동료 스트리머   <- 우리가 찾는 것
  회색   방송 주인       <- 늘 있으니 '왔다' 가 아님
  보라   진짜 매니저     <- 역할이 channel_manager
  코랄   처음 들어온 순간 <- 포인트. 이 점 하나가 '디코 합류' 입니다

⚠️ 치지직 VOD 의 '그 시각으로 가기' URL 형식은 확인하지 못했습니다. 그래서
   링크는 영상으로만 보내고 시각은 글자로 같이 보여줍니다. 영상을 열면
   크롬 확장 패널이 뜨므로 거기서 넘어갈 수 있습니다.
"""
from __future__ import annotations

import html
import json

VOD_URL = "https://chzzk.naver.com/video/{no}"

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{
  background:#faf9f7;color:#2d2a26;
  font:15px/1.6 "Pretendard","Malgun Gothic",-apple-system,sans-serif;
  padding:40px 28px 80px;
}
/* 주인장: "표는 좋았어. 선택 사항이나 uiux 고치라고, 옆에 책갈피처럼이라도"
   (2027-01-02) — 표는 그대로 두고 옆에 책갈피를 붙였습니다. */
.wrap{max-width:1180px;margin:0 auto;display:grid;
      grid-template-columns:186px minmax(0,1fr);gap:30px;align-items:start}
.marks{position:sticky;top:16px;font-size:13px;padding-top:4px}
.marks .ttl{font-size:11px;color:#a8a29c;letter-spacing:.04em;margin:0 0 7px 9px}
.marks a,.marks button{display:block;width:100%;text-align:left;border:0;background:none;
      font:inherit;color:#57534e;text-decoration:none;padding:6px 9px;border-radius:7px;
      cursor:pointer;line-height:1.3}
.marks a:hover,.marks button:hover{background:#f1efed;color:#1c1917}
.marks button.on{background:#e8f0fb;color:#185fa5}
.marks .sec{margin-bottom:14px}
.marks .who{max-height:44vh;overflow-y:auto}
.marks .who button{display:flex;justify-content:space-between;gap:8px}
.marks .who b{font-weight:500}
.marks .who i{font-style:normal;color:#b5aea7;font-size:12px}
.marks .who button.on i{color:#6a9bd4}
.marks .all{color:#a8a29c;font-size:12px}
@media (max-width:900px){
  /* 1fr 로 뒀더니 넓은 표가 컬럼을 9000px 로 밀어냈습니다. minmax(0,...) 이라야 안에서 스크롤됩니다. */
  .wrap{grid-template-columns:minmax(0,1fr);gap:12px}
  .marks{position:static}
  /* 사람 24명을 세로로 펼쳤더니 본문이 화면 밖으로 밀려났습니다. */
  .marks .sec{margin:0 0 8px}
  .marks .sec:first-child{display:flex;gap:6px;flex-wrap:wrap}
  .marks .who{display:flex;flex-wrap:wrap;gap:5px;max-height:none}
  .marks .who button{width:auto;padding:5px 10px;background:#f4f2ef}
  .marks .ttl{display:none}
}
.vid.off{display:none}
.mon{margin:0 0 12px}
.mon>summary{cursor:pointer;list-style:none;padding:9px 13px;border-radius:9px;
      background:#f4f2ef;font-size:14px;font-weight:550;color:#3b3732;
      display:flex;justify-content:space-between;align-items:center;gap:10px}
.mon>summary::-webkit-details-marker{display:none}
.mon>summary:hover{background:#ece9e5}
.mon>summary .ms{font-weight:400;font-size:12px;color:#968d84}
.mon[open]>summary{margin-bottom:9px}
.cntbadge{flex:none;font-size:11px;padding:2px 8px;border-radius:20px;
      background:#e8f0fb;color:#185fa5;font-weight:500}
.filtered .vid.off{display:none}
#nohit{display:none;padding:26px 0;text-align:center;color:#a8a29c;font-size:13px}
h1{font-size:26px;font-weight:700;letter-spacing:-.02em}
.sub{color:#8a8178;margin-top:6px;font-size:14px}

.legend{display:flex;gap:18px;flex-wrap:wrap;margin:22px 0 34px;font-size:13px}
.legend span{display:flex;align-items:center;gap:7px;color:#6b635a}
.dot{width:11px;height:11px;border-radius:3px;flex:none}
.dot.sv{background:#8fb8de}.dot.ow{background:#cac6c0}
.dot.mg{background:#c0a4d2}.dot.pt{background:#e8826e;border-radius:50%}

h2{font-size:17px;font-weight:650;margin:40px 0 4px;letter-spacing:-.01em}
h2 .n{color:#a89f95;font-weight:400;font-size:14px;margin-left:8px}
.hint{color:#9a9189;font-size:13px;margin-bottom:18px}

.card{background:#fff;border-radius:14px;padding:20px 22px;margin-bottom:12px;
      box-shadow:0 1px 3px rgba(45,42,38,.06),0 6px 18px rgba(45,42,38,.04)}
.vtitle{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:4px}
.vtitle a{color:#2d2a26;text-decoration:none;font-weight:600;font-size:15px}
.vtitle a:hover{color:#4a7fb5}
.vmeta{color:#a89f95;font-size:12.5px}

/* 사람마다 한 줄씩. 겹쳐 그렸더니 누가 누군지 안 보였습니다. */
.gantt{margin:16px 0 0}
.g{display:flex;align-items:center;gap:10px;padding:3px 0;font-size:13.5px}
.g .nm{min-width:84px;font-weight:550;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.g .tag{flex:none;min-width:64px;text-align:center;box-sizing:border-box}
.lane{position:relative;flex:1;height:18px;background:#f4f2ef;border-radius:5px;min-width:120px}
.vline{position:absolute;top:0;width:1px;height:18px;background:#e4e0da}
.seg{position:absolute;height:18px;border-radius:5px;background:#8fb8de;top:0}
.seg.ow{background:#cac6c0}.seg.mg{background:#c0a4d2}
.mark{position:absolute;width:9px;height:9px;top:4.5px;border-radius:50%;
      background:#e8826e;margin-left:-4.5px;box-shadow:0 0 0 2.5px #fff}
.g a.tm{text-decoration:none}
.tm{color:#8a8178;font-variant-numeric:tabular-nums;font-size:12px;min-width:148px;
       text-align:right;white-space:nowrap}
.g .cnt{color:#b5ada4;font-size:11.5px;min-width:52px;text-align:right}
.hours{position:relative;height:15px;color:#b5ada4;font-size:11px;
       margin:6px 220px 0 168px}
.hours span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.hours span:first-child{transform:none}
.tag{font-size:11px;padding:2px 7px;border-radius:20px;background:#eaf2f9;color:#4a7fb5}
.tag.ow{background:#f0efed;color:#8a8178}.tag.mg{background:#f3edf7;color:#8b6aa8}

/* 방송이 57편이 되니 표가 2339px 이라 페이지 전체가 가로로 넘쳤습니다.
   표만 스크롤되게 하고 사람 이름 열은 왼쪽에 붙여둡니다. */
.scroll{overflow-x:auto;overflow-y:hidden;margin:0 -22px;padding:0 22px}
.scroll::-webkit-scrollbar{height:9px}
.scroll::-webkit-scrollbar-thumb{background:#ddd9d4;border-radius:5px}
table{border-collapse:separate;border-spacing:0;font-size:13px}
th{font-weight:550;color:#8a8178;text-align:center;padding:7px 4px;font-size:11.5px;
   white-space:nowrap}
th.who{text-align:left;padding-left:2px;min-width:92px;
       position:sticky;left:0;background:#fff;z-index:2}
td{text-align:center;padding:6px 4px}
td.who{text-align:left;font-weight:550;white-space:nowrap;
       position:sticky;left:0;background:#fff;z-index:1;padding-right:12px}
tbody tr:nth-child(even){background:#fbfaf9}
tbody tr:nth-child(even) td.who{background:#fbfaf9}
.cell{display:inline-block;width:22px;height:22px;border-radius:6px;background:#f0efed}
.cell.on{background:#8fb8de}.cell.on.ow{background:#cac6c0}.cell.on.mg{background:#c0a4d2}
.cell.on{position:relative;cursor:default}
.pair{display:flex;align-items:center;gap:12px;padding:7px 0;font-size:14px}
.pair .bar{height:9px;border-radius:5px;background:#8fb8de;flex:none}
.pair .who{min-width:200px}
.pair .n{color:#a89f95;font-size:12.5px}
.none{color:#a89f95;font-size:13.5px;padding:6px 0}

.wait{padding:6px 14px}
table.wt{width:100%;font-size:13px}
.wt td{padding:4px 6px;border:0}
.wt .wn{white-space:nowrap;color:#3b352f}
.wt .wb{width:100%}
.wt .wv,.wt .wc{white-space:nowrap;text-align:right;color:#9a9089;font-size:12px}
.wbar{display:block;height:9px;border-radius:5px;background:#cfe3d6}
.wbar.thin{background:#ece8e3}
.wt tr.thin .wn{color:#aaa29a}
#wait .n{color:#9a9089}
code{background:#f4f2ef;border-radius:4px;padding:1px 5px;font-size:12px}
"""


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _hms(sec: int) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def _kind_cls(kind: str) -> str:
    return {"owner": "ow", "manager": "mg"}.get(kind, "sv")


def _kind_label(kind: str) -> str:
    return {"owner": "방송 주인", "manager": "매니저"}.get(kind, "스트리머")


def _band(video: dict) -> str:
    """
    사람마다 한 줄씩 그립니다 (간트 차트 꼴).

    처음에는 한 줄에 겹쳐 그렸는데 띠가 서로 덮여서 누가 누군지 안 보였습니다.
    채팅을 한두 건만 친 사람은 폭이 0 이라 아예 사라지기도 했습니다.
    """
    dur = max(1, int(video.get("duration") or 0))
    if dur <= 1:                       # 길이를 모르면 마지막 채팅까지로 봅니다
        dur = max([g["last_sec"] for g in video["guests"]] or [1])

    h = dur // 3600
    step = 1 if h <= 8 else (2 if h <= 16 else 3)
    marks = list(range(0, h + 1, step))
    grid = "".join(f'<span class="vline" style="left:{i*3600/dur*100:.3f}%"></span>'
                   for i in marks if 0 < i * 3600 < dur)

    lines = []
    for g in video["guests"]:
        left = min(99.0, g["first_sec"] / dur * 100)
        # 채팅 1~2건이면 구간이 0초라 안 보입니다. 최소 폭을 줍니다.
        width = max(1.2, (g["last_sec"] - g["first_sec"]) / dur * 100)
        width = min(width, 100 - left)
        cls = _kind_cls(g["kind"])
        tip = f'{g["name"]} · {_hms(g["first_sec"])}~{_hms(g["last_sec"])}'
        mark = ""
        if g["kind"] != "owner":       # 방송 주인은 '왔다' 가 아니라서 점을 안 찍습니다
            mark = (f'<div class="mark" style="left:{left:.2f}%" '
                    f'title="{_esc(g["name"])} 처음 — {_hms(g["first_sec"])}"></div>')
        tag = _kind_cls(g["kind"])
        # 들어온 시각을 누르면 그 장면에서 시작합니다.
        # 치지직 자체에는 시각 파라미터가 없어서 #t= 를 우리 확장이 읽습니다.
        jump = VOD_URL.format(no=_esc(video["video_no"])) + f'#t={g["first_sec"]}'
        lines.append(
            f'<div class="g"><span class="nm" title="{_esc(g["name"])}">{_esc(g["name"])}</span>'
            f'<span class="tag {tag if tag != "sv" else ""}">{_kind_label(g["kind"])}</span>'
            f'<span class="lane">{grid}<span class="seg {cls}" '
            f'style="left:{left:.2f}%;width:{width:.2f}%" title="{_esc(tip)}"></span>{mark}</span>'
            f'<a class="tm" href="{jump}" target="_blank" rel="noopener" '
            f'title="{_hms(g["first_sec"])} 부터 보기">{_hms(g["first_sec"])} ~ {_hms(g["last_sec"])}</a>'
            f'<span class="cnt">{g["chats"]}건</span></div>')

    # 주인장: "0H, 2H 이거는 기준이 안 돼. 어느 시간인지 알 수가 없어" (2027-01-02)
    # 숫자만 있고 세로줄이 없어서 띠가 몇 시간째인지 읽을 수 없었습니다.
    ticks = "".join(
        f'<span style="left:{i*3600/dur*100:.3f}%">{i}시간</span>' for i in marks
    ) if h else '<span style="left:0">0</span>'
    return (f'<div class="gantt">{"".join(lines)}</div>'
            f'<div class="hours">{ticks}</div>')


def _video_card(video: dict) -> str:
    url = VOD_URL.format(no=_esc(video["video_no"]))
    meta = " · ".join(x for x in (video.get("date") or "", video.get("channel") or "",
                                  f'채팅 {video.get("chat_total", 0):,}개') if x)
    # U+0001 을 구분자로 썼더니 브라우저가 지워서 57편 중 1편만 걸렸습니다.
    # HTML 에 못 쓰는 문자입니다. JSON 으로 담습니다.
    who = json.dumps([g["name"] for g in video["guests"] if g["kind"] == "streamer"],
                     ensure_ascii=False)
    # 매니저는 보이기만 하고 안 셉니다. digCutter 둘뿐인 방송이 "2명" 이었습니다.
    n = sum(1 for g in video["guests"] if g["kind"] == "streamer")
    return (f'<div class="card vid" data-who="{_esc(who)}"><div class="vtitle">'
            f'<span class="cntbadge">{n}명</span>'
            f'<a href="{url}" target="_blank" rel="noopener">{_esc(video["title"])}</a>'
            f'<span class="vmeta">{_esc(meta)}</span></div>'
            + (_band(video) if video["guests"] else '<div class="none">손님 없음</div>')
            + '</div>')


def _table(data: dict) -> str:
    # 손님이 아무도 안 온 방송은 빈 열이라 뜻이 없습니다.
    # 225편을 다 넣었더니 표가 9000px 이 되어 페이지를 밀어냈습니다.
    videos = [v for v in data["videos"]
              if any(g["kind"] == "streamer" for g in v["guests"])]
    if not videos:
        return '<div class="card"><div class="none">손님이 온 방송이 없습니다</div></div>'
    people = [p for p in data["people"] if p["kind"] != "owner"] + \
             [p for p in data["people"] if p["kind"] == "owner"]
    if not people:
        return '<div class="card"><div class="none">아직 손님이 없습니다</div></div>'

    head = "".join(f'<th title="{_esc(v["title"])}">{_esc((v.get("date") or "?")[5:])}</th>'
                   for v in videos)
    body = []
    for p in people:
        cells = []
        for v in videos:
            g = next((x for x in v["guests"] if x["name"] == p["name"]), None)
            if g:
                tip = f'{v["title"]} · {_hms(g["first_sec"])} 부터 · 채팅 {g["chats"]}건'
                cells.append(f'<td><span class="cell on {_kind_cls(g["kind"])}" '
                             f'title="{_esc(tip)}"></span></td>')
            else:
                cells.append('<td><span class="cell"></span></td>')
        body.append(f'<tr><td class="who">{_esc(p["name"])}</td>{"".join(cells)}</tr>')
    return (f'<div class="card"><div class="scroll">'
            f'<table><thead><tr><th class="who">사람</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div></div>')


def _pairs(data: dict) -> str:
    pairs = [x for x in data["pairs"] if x["n"] >= 1]
    if not pairs:
        return '<div class="card"><div class="none">같이 나온 짝이 아직 없습니다</div></div>'
    top = max(x["n"] for x in pairs)
    if top <= 1:
        # 전부 1편이면 막대 길이가 다 같아서 그리는 뜻이 없습니다.
        # 방송을 더 모아야 "자주 붙는" 이 드러납니다.
        names = ", ".join(f'{x["a"]}+{x["b"]}' for x in pairs[:6])
        return ('<div class="card"><div class="none">'
                f'아직 두 번 이상 겹친 조합이 없습니다 ({len(pairs)}가지가 모두 1편). '
                '방송을 더 모으면 여기에 자주 붙는 짝이 드러납니다.<br>'
                f'<span style="color:#b5ada4;font-size:12.5px">지금까지: {_esc(names)} …</span>'
                '</div></div>')
    rows = []
    for x in pairs[:16]:
        w = max(10, x["n"] / top * 210)
        rows.append(f'<div class="pair"><span class="who">{_esc(x["a"])} + {_esc(x["b"])}</span>'
                    f'<span class="bar" style="width:{w:.0f}px"></span>'
                    f'<span class="n">{x["n"]}편</span></div>')
    return f'<div class="card">{"".join(rows)}</div>'


def _by_month(videos: list[dict]) -> str:
    """월별로 묶습니다. 주인장: "쫙 내리면 쫙 나오는 게 말이 안 되잖아" (2027-01-02)

    손님이 아무도 안 온 방송은 뺍니다. 볼 이유가 없습니다.
    """
    live = [v for v in videos
            if any(g["kind"] == "streamer" for g in v["guests"])]
    if not live:
        return '<div class="card"><div class="none">손님이 온 방송이 없습니다</div></div>'

    groups: dict[str, list[dict]] = {}
    for v in sorted(live, key=lambda x: x.get("date") or "", reverse=True):
        key = (v.get("date") or "????-??")[:7]
        groups.setdefault(key, []).append(v)

    biggest = max(groups, key=lambda k: len(groups[k]))
    out = []
    for i, (month, items) in enumerate(groups.items()):
        heads = sum(sum(1 for g in v["guests"] if g["kind"] == "streamer") for v in items)
        label = f'{month[:4]}년 {month[5:7]}월' if "?" not in month else "날짜 모름"
        # 방송이 제일 많은 달을 펼칩니다. 첫 달만 펼쳤더니 1편짜리가 열리고
        # 14편짜리가 접혀 있었습니다.
        op = " open" if month == biggest else ""
        out.append(
            f'<details class="mon"{op}><summary>{label}'
            f'<span class="ms">방송 {len(items)}편 · 들어온 순간 {heads}번</span></summary>'
            + "".join(_video_card(v) for v in items) + '</details>')
    return "".join(out)


def _waiting(data: dict) -> str:
    """명단에 없어서 뺀 사람입니다.

    주인장: "점점점 늘어나는 거야 ... 일단 나한테 허락받고 추가하자야" (2027-01-02)
    그래서 자동으로 넣지 않고 여기 쌓아만 둡니다. roster.txt 에 이름을 적으면
    다음 번부터 위쪽 대시보드에 나옵니다.
    """
    rows = data.get("waiting") or []
    if not rows:
        return ('<div class="card"><div class="none">'
                '명단 밖에서 새로 잡힌 사람이 없습니다</div></div>')
    # 많이 나온 사람이 위로 옵니다. 1편 1줄짜리는 아래로 밀립니다.
    top = max(r["videos"] for r in rows)
    out = ['<div class="card wait"><table class="wt"><tbody>']
    for r in rows:
        w = max(4, round(r["videos"] / top * 100))
        thin = " thin" if r["videos"] == 1 and r["chats"] <= 3 else ""
        out.append(
            f'<tr class="{thin.strip()}"><td class="wn">{_esc(r["name"])}</td>'
            f'<td class="wb"><span class="wbar{thin}" style="width:{w}%"></span></td>'
            f'<td class="wv">{r["videos"]}편</td>'
            f'<td class="wc">{r["chats"]}줄</td></tr>')
    out.append('</tbody></table></div>')
    return "".join(out)


def _marks(data: dict) -> str:
    """옆에 붙는 책갈피입니다. 섹션으로 뛰고, 사람을 눌러 그 사람 방송만 봅니다."""
    # people["videos"] 는 자기 방송까지 셉니다. 독케익 6편 = 자기 방송 5 + 손님 1.
    # 책갈피로 거르면 손님으로 나온 것만 남으니, 숫자도 그것으로 맞춥니다.
    # 주인장이 보고 싶은 것도 "남의 방송에 놀러 온 것" 입니다.
    visits: dict[str, int] = {}
    for v in data["videos"]:
        for g in v["guests"]:
            if g["kind"] == "streamer":      # 방송 주인도 매니저도 아닌 사람만
                visits[g["name"]] = visits.get(g["name"], 0) + 1
    people = sorted(visits.items(), key=lambda kv: (-kv[1], kv[0]))
    who = "".join(
        f'<button type="button" data-name="{_esc(name)}">'
        f'<b>{_esc(name)}</b><i>{n}</i></button>'
        for name, n in people)
    return (
        '<nav class="marks">'
        '<div class="sec">'
        '<div class="ttl">어디로</div>'
        '<a href="#when">언제 있었나</a>'
        '<a href="#grid">누가 어느 회차에</a>'
        '<a href="#pair">자주 붙는 짝</a>'
        '<a href="#wait">명단 밖 후보</a>'
        '</div>'
        '<div class="sec">'
        '<div class="ttl">누구만 볼까</div>'
        '<button type="button" class="all" data-name="">전체 보기</button>'
        f'<div class="who">{who}</div>'
        '</div></nav>')


SCRIPT = """
(function(){
  var marks = document.querySelectorAll('.marks .who button, .marks .all');
  var cards = document.querySelectorAll('.vid');
  var none  = document.getElementById('nohit');
  var picked = '';
  function paint(){
    var hit = 0;
    cards.forEach(function(c){
      var list = JSON.parse(c.dataset.who || '[]');
      var on = !picked || list.indexOf(picked) >= 0;
      c.classList.toggle('off', !on);
      if (on) hit++;
    });
    none.style.display = hit ? 'none' : 'block';
    marks.forEach(function(b){
      b.classList.toggle('on', (b.dataset.name || '') === picked && !!picked);
    });
  }
  marks.forEach(function(b){
    b.addEventListener('click', function(){
      var name = b.dataset.name || '';
      picked = (picked === name) ? '' : name;   // 한 번 더 누르면 풀립니다
      paint();
      document.getElementById('when').scrollIntoView({block:'start'});
    });
  });
})();
"""


def render(data: dict) -> str:
    videos = data["videos"]
    guests = [p for p in data["people"] if p["kind"] == "streamer"]
    debuts = sum(1 for v in videos for g in v["guests"] if g["kind"] == "streamer")
    summary = (f'방송 {len(videos)}편 · 다녀간 사람 {len(guests)}명 · '
               f'들어온 순간 {debuts}번')
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>누가 언제 왔나</title><style>{CSS}</style></head>
<body><div class="wrap">
{_marks(data)}
<main>
<h1>누가 언제 디코에 왔나</h1>
<div class="sub">{_esc(summary)} — 받아둔 채팅만 읽어서 만들었습니다 (음성·AI 안 씀)</div>
<div class="legend">
  <span><i class="dot sv"></i>동료 스트리머</span>
  <span><i class="dot ow"></i>방송 주인 (늘 있음)</span>
  <span><i class="dot mg"></i>진짜 매니저</span>
  <span><i class="dot pt"></i>처음 들어온 순간</span>
</div>

<h2 id="when">언제 있었나<span class="n">띠 위에 마우스를 올리면 시각이 나옵니다</span></h2>
<div class="hint">제목을 누르면 그 다시보기가 열립니다. 코랄색 점이 디코에 들어온 순간입니다.</div>
{_by_month(videos)}
<div id="nohit">그 사람이 나온 방송이 없습니다</div>

<h2 id="grid">누가 어느 회차에<span class="n">칸에 마우스를 올리면 들어온 시각이 나옵니다</span></h2>
<div class="hint">가로는 날짜순입니다. 빈칸은 그 방송에 안 온 것입니다. 표가 넓으면 옆으로 밀어서 보세요 (사람 이름은 따라옵니다).</div>
{_table(data)}

<h2 id="pair">자주 붙는 짝</h2>
<div class="hint">같은 방송에 함께 나온 횟수입니다. 방송 주인은 늘 있으니 뺐습니다.</div>
{_pairs(data)}

<h2 id="wait">명단 밖 후보<span class="n">{len(data.get("waiting") or [])}명</span></h2>
<div class="hint">뱃지는 달렸지만 <code>roster.txt</code> 에 없어서 위쪽에는 안 넣은 사람입니다. 흐린 줄은 1편에 3줄 이하로, 디코에 들어온 게 아니라 채팅창에 인사만 하고 간 쪽에 가깝습니다. 넣고 싶은 이름을 <code>roster.txt</code> 의 <code>[손님]</code> 아래에 적으면 다음 번부터 올라옵니다.</div>
{_waiting(data)}
</main></div><script>{SCRIPT}</script></body></html>"""
