# -*- coding: utf-8 -*-
"""
torture_test.py - 고문 테스트

깨뜨릴 작정으로 짠 입력들을 실제 코드에 넣어 봅니다.
'통과'가 목표가 아니라 '어디서 터지나'를 찾는 게 목표입니다.

    python tools/torture_test.py

여기서 나온 결함은 tests/test_core.py 에 회귀 테스트로 옮겨 두세요.
(그래야 다음에 같은 자리가 다시 무너지지 않습니다)
"""
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from modules import title_style as ts
from modules import timeline_group as tg
from modules import trigger_learner as tl
from modules import llm_prompt as lp
from modules.chat_crawler import _parse_chat_item, analyze_chat_peaks, slice_chat_around

FAILS = []

def probe(name, fn):
    """터지면 기록하고 계속. 조용히 이상한 값을 뱉어도 기록."""
    try:
        result = fn()
        if result is not None:
            FAILS.append((name, "이상한 결과", str(result)[:160]))
            print(f"  ⚠️  {name}\n        {str(result)[:150]}")
        else:
            print(f"  ✅ {name}")
    except Exception as exc:
        FAILS.append((name, type(exc).__name__, str(exc)[:160]))
        print(f"  💥 {name}\n        {type(exc).__name__}: {str(exc)[:150]}")

print("=" * 74)
print("  1. title_style — 악의적/기괴한 제목")
print("=" * 74)

def t_polish_types():
    for bad in (None, 123, 4.5, [], {}, b"bytes", object()):
        out = ts.polish(bad)
        if not isinstance(out, str):
            return f"polish({bad!r}) -> {type(out)}"
    return None
probe("polish 가 str 이 아닌 입력을 받아도 str 을 돌려주나", t_polish_types)

def t_polish_pathological():
    cases = ["", "   ", "\n\n\t", ".", "...", "。", "1.", "- ", "제목:",
             "가"*10000, "\x00\x01\x02", "🔥"*500, "\u202e역순텍스트",
             "장면"*100, "제목: 제목: 제목: x"]
    for c in cases:
        out = ts.polish(c)
        if len(out) > ts.TITLE_LEN_HARD_MAX:
            return f"길이 상한 초과: {len(out)}자 (입력 {c[:20]!r})"
    return None
probe("polish 병리적 입력 (빈값·10000자·널바이트·이모지·RTL)", t_polish_pathological)

def t_style_flags_types():
    for bad in (None, 123, [], {}):
        ts.style_flags(bad)
        ts.style_score(bad)
    return None
probe("style_flags/score 가 타입 오류에 안 죽나", t_style_flags_types)

def t_polish_idempotent():
    for c in ["고래 발견 장면", '"니니아"', "1. x.", "알겠어요, 씨."]:
        once, twice = ts.polish(c), ts.polish(ts.polish(c))
        if once != twice:
            return f"멱등 아님: {c!r} -> {once!r} -> {twice!r}"
    return None
probe("polish 를 두 번 걸어도 같은 결과인가 (멱등성)", t_polish_idempotent)

def t_expected_peak():
    for d in (None, 0, -1, 1e12, float("nan"), float("inf"), "문자열"):
        try:
            n = ts.expected_peak_count(d)
            if not isinstance(n, int) or n < 1:
                return f"expected_peak_count({d!r}) -> {n!r}"
        except (TypeError, ValueError):
            pass   # 명시적 거부는 허용
    return None
probe("expected_peak_count 음수·NaN·무한대·문자열", t_expected_peak)

print()
print("=" * 74)
print("  2. timeline_group — 2단 구조")
print("=" * 74)

def t_attach_empty():
    for bad in ([], [{}], [{"time_sec": 0}], [{"type": "join"}]):
        tg.attach_subitems(bad)
    return None
probe("attach_subitems 빈 항목·필드 없는 항목", t_attach_empty)

def t_attach_same_time():
    items = [{"time_sec": 100, "type": "join", "title": "a"}] * 1
    items += [{"time_sec": 100, "type": "funny", "title": f"b{i}"} for i in range(10)]
    out = tg.attach_subitems(items)
    subs = [i for i in out if i["level"] == 1]
    if subs:
        return f"시간차 0인데 {len(subs)}개가 서브로 묶임 (gap>0 조건 위반)"
    return None
probe("모든 항목의 시각이 동일할 때", t_attach_same_time)

def t_attach_negative():
    items = [{"time_sec": 500, "type": "join", "title": "부모"},
             {"time_sec": -100, "type": "funny", "title": "음수"},
             {"time_sec": 0, "type": "funny", "title": "영"}]
    out = tg.attach_subitems(items)
    if any(i.get("level") not in (0, 1) for i in out):
        return "level 이 0/1 이 아님"
    return None
probe("음수 시각이 섞여 있을 때", t_attach_negative)

def t_attach_huge():
    items = [{"time_sec": i * 30, "type": "join" if i % 2 == 0 else "funny",
              "title": f"t{i}"} for i in range(20000)]
    t0 = time.time()
    tg.attach_subitems(items)
    el = time.time() - t0
    if el > 3.0:
        return f"20,000개 처리에 {el:.1f}초 (느림)"
    return None
probe("항목 20,000개 (성능)", t_attach_huge)

def t_sections_garbage():
    items = [{"time_sec": s} for s in range(0, 10000, 600)]
    for bad in (None, "문자열", 123, [None], [123], [[]], [{"start": None}],
                [{"title": None, "start": "0:00:00"}],
                [{"start": "abc", "title": "x"}],
                [{"start": "0:10:00", "title": {"nested": "dict"}}]):
        tg._sanitize_sections(bad, items)
    return None
probe("_sanitize_sections 쓰레기 입력 10종", t_sections_garbage)

def t_sections_injection():
    items = [{"time_sec": s} for s in range(0, 10000, 600)]
    evil = [{"start": "0:10:00", "title": "래프트 】\n【 가짜섹션", "note": "x"}]
    out = tg._sanitize_sections(evil, items)
    if out and ("】" in out[0]["title"] or "\n" in out[0]["title"]):
        return f"섹션 제목에 닫는 괄호/개행이 그대로 통과: {out[0]['title']!r}"
    return None
probe("섹션 제목에 '】' 를 넣어 가짜 섹션 위조 시도", t_sections_injection)

def t_render_garbage():
    for bad_tl in ([], [{}], [{"time_sec": None}], [{"title": None, "time_sec": 0}]):
        tg.render_timeline(bad_tl, None)
    tg.render_timeline([{"time_sec": 0, "title": "x"}], [{"start_sec": 0}])
    return None
probe("render_timeline 필드 빠진 항목", t_render_garbage)

def t_render_order():
    tl_ = [{"time_sec": 300, "time": "0:05:00", "title": "뒤", "level": 0},
           {"time_sec": 100, "time": "0:01:40", "title": "앞", "level": 0}]
    secs = [{"start_sec": 9999, "start": "2:46:39", "title": "미래섹션"}]
    text = tg.render_timeline(tl_, secs)
    if text.index("앞") > text.index("뒤"):
        return "정렬이 안 됨"
    if "미래섹션" not in text:
        return "모든 항목보다 뒤에 있는 섹션이 통째로 사라짐"
    return None
probe("역순 입력 + 마지막 항목보다 뒤에 시작하는 섹션", t_render_order)

print()
print("=" * 74)
print("  3. trigger_learner — 역할·이름")
print("=" * 74)

def t_roles_garbage():
    for bad in ([], [{}], [{"role": None}], [{"role": 123}],
                [{"role": "streamer"}], [{"role": "streamer", "author": None}],
                [{"role": "streaming_chat_manager", "author": ""}],
                [{"role": "streaming_chat_manager", "author": "   "}],
                [{"role": "streaming_chat_manager", "author": 12345}]):
        r = tl.collect_chat_roles(bad)
        if not isinstance(r.get("managers"), list):
            return f"managers 가 list 가 아님: {r}"
        if any(not m for m in r["managers"]):
            return f"빈 이름이 매니저로 들어감: {r['managers']!r}"
    return None
probe("collect_chat_roles 쓰레기 role/author", t_roles_garbage)

def t_nick_clean():
    cases = {"만디 2": "만디", "연 리": "연리", "  공백  ": "공백",
             "123": "", "2": "", "aaa 999": "aaa"}
    bad = []
    for src, want in cases.items():
        got = tl._clean_nickname(src)
        if got != want:
            bad.append(f"{src!r}->{got!r}(기대 {want!r})")
    return "; ".join(bad) if bad else None
probe("_clean_nickname 닉네임 정리 규칙", t_nick_clean)

def t_guests_garbage():
    for bad in (None, "", 123, [], {}, "(w. )", "(w.)", "[with ]",
                "(w. " + "가"*500 + ")", "(w. a,b,c,d,e,f,g,h,i,j,k)",
                "(((w. 중첩)))", "(w. (w. 재귀))"):
        out = tl.extract_guests_from_title(bad)
        if not isinstance(out, list):
            return f"list 가 아님: {out!r}"
        if any(not isinstance(n, str) or not n for n in out):
            return f"빈/비문자 이름: {out!r}"
    return None
probe("extract_guests_from_title 기괴한 제목", t_guests_garbage)

def t_discover_garbage():
    for bad in ([], [{}], [{"minute": 0}], [{"minute": 0, "content": None}],
                [{"minute": "문자", "content": "x", "author": "a"}]):
        try:
            tl.discover_names(bad)
        except (TypeError, ValueError, KeyError) as e:
            return f"{bad} 에서 {type(e).__name__}: {e}"
    return None
probe("discover_names 필드 빠진 채팅", t_discover_garbage)

def t_discover_perf():
    chat = [{"minute": i // 40, "sec": i, "author": f"u{i%300}",
             "content": "가나다라마 바사아자차 " * 4, "role": "common_user"}
            for i in range(60000)]
    t0 = time.time()
    tl.discover_names(chat)
    el = time.time() - t0
    if el > 15.0:
        return f"6만 건에 {el:.1f}초"
    return None
probe("discover_names 6만 건 (성능)", t_discover_perf)

print()
print("=" * 74)
print("  4. evidence_confidence / sanitize_chapter")
print("=" * 74)

def t_conf_garbage():
    for peak in (None, {}, {"debut": None}, {"debut": "문자열"},
                 {"spike_ratio": "abc"}, {"arrival_count": None}):
        for dlg in (None, [], [{}]):
            for h in (None, {}, {"speakers": None}, {"speakers": "x"},
                      {"title_candidates": None}, {"title_candidates": "x"}):
                try:
                    c = lp.evidence_confidence(peak, dlg, h)
                except Exception as e:
                    return f"peak={peak} h={h} -> {type(e).__name__}: {e}"
                if not (0.0 <= c <= 1.0):
                    return f"범위 벗어남: {c}"
    return None
probe("evidence_confidence 모든 조합의 쓰레기 입력", t_conf_garbage)

def t_sanitize_garbage():
    for parsed in ({}, {"title": None}, {"title": 123}, {"title": []},
                   {"title": "x", "time": None}, {"title": "x", "time": []},
                   {"title": "x", "confidence": [1]}):
        for peak in (None, {}, {"start_sec": "abc"}, {"start_sec": 10, "end_sec": 5}):
            try:
                lp.sanitize_chapter(parsed, peak, None, None)
            except Exception as e:
                return f"parsed={parsed} peak={peak} -> {type(e).__name__}: {e}"
    return None
probe("sanitize_chapter 쓰레기 LLM 응답", t_sanitize_garbage)

def t_conf_monotonic():
    """근거가 늘어나면 신뢰도가 줄어들면 안 된다."""
    base = lp.evidence_confidence({}, None, {})
    more = lp.evidence_confidence({"debut": ["x"]}, None, {})
    most = lp.evidence_confidence({"debut": ["x"]}, [{"text": "a"}] * 20,
                                  {"speakers": {"count": 2}})
    if not (base <= more <= most):
        return f"단조성 위반: {base} / {more} / {most}"
    return None
probe("근거가 늘면 신뢰도도 늘어나는가 (단조성)", t_conf_monotonic)

print()
print("=" * 74)
print("  5. chat_crawler — 역할 파싱 · 슬라이스")
print("=" * 74)

def t_parse_role():
    cases = [
        {"playerMessageTime": 0, "content": "x", "profile": None},
        {"playerMessageTime": 0, "content": "x", "profile": "깨진JSON{"},
        {"playerMessageTime": 0, "content": "x", "profile": "[]"},
        {"playerMessageTime": 0, "content": "x", "profile": "{}"},
        {"playerMessageTime": 0, "content": "x",
         "profile": json.dumps({"userRoleCode": None})},
        {"playerMessageTime": 0, "content": "x",
         "profile": json.dumps({"userRoleCode": 123})},
        {"playerMessageTime": 0, "content": "x",
         "profile": json.dumps({"userRoleCode": {"nested": 1}})},
    ]
    for c in cases:
        p = _parse_chat_item(c)
        if p is not None and not isinstance(p.get("role"), str):
            return f"role 이 str 이 아님: {p.get('role')!r}"
    return None
probe("_parse_chat_item 깨진 profile / 이상한 userRoleCode", t_parse_role)

def t_slice_edge():
    chat = [{"sec": i, "content": "x" * 50, "minute": 0} for i in range(1000)]
    for a, b in ((0, 0), (100, 50), (-999, 999999), (0, 10**9)):
        out = slice_chat_around(chat, a, b)
        if not isinstance(out, list):
            return f"list 가 아님"
    # 예산보다 첫 항목이 더 클 때 전부 날아가면 안 된다
    huge = [{"sec": 0, "content": "가" * 999999, "minute": 0}]
    out = slice_chat_around(huge, 0, 10)
    if not out:
        return "메시지 1건이 예산보다 크면 결과가 통째로 빔 (LLM이 아무 채팅도 못 봄)"
    return None
probe("slice_chat_around 역전 구간·거대 메시지", t_slice_edge)

def t_peaks_garbage():
    for bad in ([], [{}], [{"minute": 0}],
                [{"minute": 0, "content": "x"}],
                [{"minute": -5, "content": "x", "sec": 0, "author": "a"}]):
        try:
            analyze_chat_peaks(bad)
        except (KeyError, TypeError, ValueError, IndexError) as e:
            return f"{str(bad)[:40]} -> {type(e).__name__}: {e}"
    return None
probe("analyze_chat_peaks 필드 빠진 채팅", t_peaks_garbage)

print()
print("=" * 74)
print("  6. KeyPool 동시성")
print("=" * 74)

def t_keypool_threads():
    pool = lp.KeyPool(["k1", "k2", "k3"], rpm=1000, total_rpm=1000, scope="key")
    errors = []
    def worker():
        try:
            for _ in range(200):
                pool.acquire()
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}")
    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads: t.start()
    for t in threads: t.join(timeout=25)
    if any(t.is_alive() for t in threads):
        return "스레드가 25초 안에 안 끝남 (교착 의심)"
    return errors[0] if errors else None
probe("8스레드 × 200회 동시 acquire", t_keypool_threads)

def t_keypool_all_dead():
    pool = lp.KeyPool(["k1", "k2"])
    pool.mark_dead("k1"); pool.mark_dead("k2")
    try:
        pool.acquire()
        return "모든 키가 죽었는데 acquire 가 성공함"
    except lp.LLMError:
        return None
probe("모든 키 사망 시 무한대기가 아니라 예외인가", t_keypool_all_dead)

def t_reject_flow():
    pool = lp.KeyPool(["k1", "k2"])
    pool.mark_rejected("k1", permanent=False)
    if "k1" not in pool.alive:
        return "403 한 번에 키가 죽음 (모델 문제일 수 있는데)"
    pool.mark_rejected("k1", permanent=False)
    if "k1" in pool.alive:
        return "403 두 번인데도 안 죽음"
    return None
probe("403 → 1회 보류, 2회 폐기", t_reject_flow)

print()
print("=" * 74)
if FAILS:
    print(f"  ❌ 문제 {len(FAILS)}건")
    for name, kind, detail in FAILS:
        print(f"\n  · {name}\n      [{kind}] {detail}")
else:
    print("  ✅ 전부 버팀")
print("=" * 74)
