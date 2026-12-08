#!/usr/bin/env python3

import os
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
TOOLS_OPS = os.path.join(REPO_ROOT, "tools/ops")
if TOOLS_OPS not in sys.path:
    sys.path.insert(0, TOOLS_OPS)

from phasegate_report import parse_log, compute_reconciliation, phase_rank, PHASE_ORDER, compute_cross_arm_reconciliation
from p1n1_oracle import evaluate_p1n1

def test_phase_ordering():
    assert phase_rank("PC_LCP:L0") < phase_rank("PC_LCP:L1"), "Lane 0 should precede Lane 1"
    assert phase_rank("PC_LCP:L0") < phase_rank("PC_RESTORE:L0:gdn"), "LCP must precede RESTORE"
    assert phase_rank("PC_RESTORE:L0:gdn") < phase_rank("PC_TAIL:L0"), "RESTORE must precede TAIL"
    assert phase_rank("PC_TAIL:L0") < phase_rank("PC_CAPT:L0"), "TAIL must precede CAPT"
    assert phase_rank("PC_CAPT:L0") < phase_rank("P0_PREFILL"), "CAPT must precede P0_PREFILL"
    assert phase_rank("P0_PREFILL") < phase_rank("PC_DECODE0:L0"), "P0_PREFILL must precede DECODE0"
    assert phase_rank("PC_DECODE0:L0") < phase_rank("P1_SEED_FUSE"), "DECODE0 must precede P1_SEED_FUSE"
    print("✓ test_phase_ordering passed")

def test_two_lane_concurrency_survival():
    log_lines = [
        "PG step=0 phase=PC_CAPT:L0 rank=0 h=1111222233334444 extra=lane=0 ledger=100 snap_tc=100 gdn_ckpt=100 park=1111 mtp=0",
        "PG step=0 phase=PC_CAPT:L0 rank=1 h=1111222233334444 extra=lane=0 ledger=100 snap_tc=100 gdn_ckpt=100 park=1111 mtp=0",
        "PG step=0 phase=PC_CAPT:L1 rank=0 h=5555666677778888 extra=lane=1 ledger=200 snap_tc=200 gdn_ckpt=200 park=2222 mtp=0",
        "PG step=0 phase=PC_CAPT:L1 rank=1 h=5555666677778888 extra=lane=1 ledger=200 snap_tc=200 gdn_ckpt=200 park=2222 mtp=0",
        "PG step=0 phase=PC_RESTORE rank=0 h=aaaa1111 extra=lane=0 kind=gdn len=100 hash=aaaa",
        "PG step=0 phase=PC_RESTORE rank=1 h=aaaa1111 extra=lane=0 kind=gdn len=100 hash=aaaa",
        "PG step=0 phase=PC_RESTORE rank=0 h=bbbb2222 extra=lane=1 kind=gdn len=200 hash=bbbb",
        "PG step=0 phase=PC_RESTORE rank=1 h=bbbb2222 extra=lane=1 kind=gdn len=200 hash=bbbb",
    ]
    events, steps, phases, ranks = parse_log(log_lines)
    
    assert (0, "PC_CAPT:L0") in events, "Lane 0 PC_CAPT missing"
    assert (0, "PC_CAPT:L1") in events, "Lane 1 PC_CAPT missing (clobbered by Lane 0)"
    assert events[(0, "PC_CAPT:L0")][0]["hash"] == "1111222233334444"
    assert events[(0, "PC_CAPT:L1")][0]["hash"] == "5555666677778888"

    assert (0, "PC_RESTORE:L0:gdn") in events, "Lane 0 PC_RESTORE missing"
    assert (0, "PC_RESTORE:L1:gdn") in events, "Lane 1 PC_RESTORE missing (clobbered by Lane 0)"
    assert events[(0, "PC_RESTORE:L0:gdn")][0]["hash"] == "aaaa1111"
    assert events[(0, "PC_RESTORE:L1:gdn")][0]["hash"] == "bbbb2222"

    recon = compute_reconciliation(events, steps, phases, ranks)
    assert recon["verdict"]["code"] == "NO_DIVERGENCE_OBSERVED"
    assert recon["total_pairs"] == 4
    print("✓ test_two_lane_concurrency_survival passed")

def test_r1_demotion_counting():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_LCP:L0 rank=0 h=1234567812345678 extra=lane=0 lcp=42 source=NONE ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_LCP:L0 rank=1 h=1234567812345678 extra=lane=0 lcp=42 source=NONE ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_DECODE0:L0 rank=0 h=8765432187654321 extra=lane=0 tok=100 round=0 acc=1
PG step=0 phase=PC_DECODE0:L0 rank=1 h=8765432187654321 extra=lane=0 tok=100 round=0 acc=1
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        events, steps, phases, ranks = parse_log(content.splitlines())
        recon = compute_reconciliation(events, steps, phases, ranks)
        assert recon["verdict"]["code"] == "NO_DIVERGENCE_OBSERVED"

        with tempfile.NamedTemporaryFile("w+", delete=False) as jf:
            j_path = jf.name
        
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 0, f"R1 demotion must PASS, got exit {ret}"
        assert res["verdict"] == "PASS"
        assert res["demoted"] == 1, f"Expected 1 demotion, got {res['demoted']}"
        assert res["requests_passed"] == 1
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
        if os.path.exists(j_path): os.unlink(j_path)
    print("✓ test_r1_demotion_counting passed")

def test_lcp_snap_above_park_demotes_to_gdnckpt():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_LCP:L0 rank=0 h=1111111111111111 extra=lane=0 lcp=64 source=GDNCKPT ledger=130 req=0 assigned_from=0
PG step=0 phase=PC_LCP:L0 rank=1 h=1111111111111111 extra=lane=0 lcp=64 source=GDNCKPT ledger=130 req=0 assigned_from=0
PG step=0 phase=PC_DECODE0:L0 rank=0 h=8765432187654321 extra=lane=0 tok=100 round=0 acc=1
PG step=0 phase=PC_DECODE0:L0 rank=1 h=8765432187654321 extra=lane=0 tok=100 round=0 acc=1
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 0, f"Demotion to GDNCKPT must PASS, got exit {ret}"
        assert res["verdict"] == "PASS"
        assert res["demoted"] == 0, f"GDNCKPT hit must NOT be counted as R1 demoted, got {res['demoted']}"
        assert res["requests_passed"] == 1
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_lcp_snap_above_park_demotes_to_gdnckpt passed")

def test_r2_routing_park_restore_mismatch():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_LCP:L0 rank=0 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_LCP:L0 rank=1 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=bbbbbbbbbbbbbbbb extra=lane=0 kind=gdn len=100 hash=bbbb
PG step=0 phase=PC_DECODE0:L0 rank=0 h=cccccccccccccccc extra=lane=0 tok=100 round=0 acc=1
PG step=0 phase=PC_DECODE0:L0 rank=1 h=dddddddddddddddd extra=lane=0 tok=101 round=0 acc=0
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 1, f"R2 mismatch must FAIL, got exit {ret}"
        assert res["verdict"] == "FAIL"
        assert res["tail_predicate"] == "INPUTS-DIFFER:PC_RESTORE:L0:gdn"
        assert "R2_PARK_IMAGE_INCOMPLETE" in res["reading_rule"]
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_r2_routing_park_restore_mismatch passed")

def test_r3_routing_tail_prefill_divergence():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_LCP:L0 rank=0 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_LCP:L0 rank=1 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa
PG step=0 phase=PC_TAIL:L0 rank=0 h=3333333333333333 extra=lane=0 from=128 to=256 t0=128 chunks=1
PG step=0 phase=PC_TAIL:L0 rank=1 h=3333333333333333 extra=lane=0 from=128 to=256 t0=128 chunks=1
PG step=0 phase=PC_CAPT:L0 rank=0 h=4444444444444444 extra=lane=0 ledger=256 snap_tc=256 gdn_ckpt=256 park=4444 mtp=0
PG step=0 phase=PC_CAPT:L0 rank=1 h=4444444444444444 extra=lane=0 ledger=256 snap_tc=256 gdn_ckpt=256 park=4444 mtp=0
PG step=0 phase=PC_DECODE0:L0 rank=0 h=5555555555555555 extra=lane=0 tok=100 round=0 acc=1
PG step=0 phase=PC_DECODE0:L0 rank=1 h=5555555555555555 extra=lane=0 tok=100 round=0 acc=1
HTTP/1.1 200 OK finish_reason=stop
ERROR: output tokens differ between ON-arm and OFF-arm!
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 1, f"R3 mismatch must FAIL, got exit {ret}"
        assert res["verdict"] == "FAIL"
        assert res["tail_predicate"] == "TAIL_PREFILL_DIVERGENCE:PC_ALL_MATCH"
        assert "R3_TAIL_PREFILL_DIVERGENCE" in res["reading_rule"]
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_r3_routing_tail_prefill_divergence passed")

def test_r4_routing_mtp_round_divergence():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_DECODE0:L0 rank=0 h=5555555555555555 extra=lane=0 tok=100 round=0 acc=1
PG step=0 phase=PC_DECODE0:L0 rank=1 h=5555555555555555 extra=lane=0 tok=100 round=0 acc=1
PG step=1 phase=P3_VERIFY_SHARD rank=0 h=6666666666666666 extra=shard=0
PG step=1 phase=P3_VERIFY_SHARD rank=1 h=7777777777777777 extra=shard=1
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 1, f"R4 mismatch must FAIL, got exit {ret}"
        assert res["verdict"] == "FAIL"
        assert res["tail_predicate"] == "MTP_ROUND_STATE_DIVERGENCE:P3_VERIFY_SHARD@step1"
        assert "R4_MTP_ROUND_STATE_HAZARD" in res["reading_rule"]
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_r4_routing_mtp_round_divergence passed")

def test_r5_warmup_absorption():
    content = """
[D2-SS-STATS] rounds=2 accepted=1 acc_rate=0.500 tok/round=1.00 gen=2 decode=0.05s decode_tps=40.0
listening on http://127.0.0.1:8000
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 0, f"Must PASS with warmup skipped, got exit {ret}"
        assert res["warmup_skipped"] == 1
        assert res["requests_total"] == 1
        assert res["requests_passed"] == 1
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_r5_warmup_absorption passed")

def test_restore_lane_cache_stats_parsing():
    content = """
listening on http://127.0.0.1:8000
batched lane 0: prefix hit: 512 tok (source=snap, ledger=1024)
batched lane 1: prefix hit: 256 tok (source=gdnckpt, ledger=512)
[request] reuse=RestoreLaneCache ttft=12.4ms
[MB-PC-STATS] hits=2 demoted=1 restored_tokens=768
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        pc = res["prefix_cache"]
        assert pc["hits"] == 2, f"Expected 2 hits, got {pc['hits']}"
        assert pc["demoted"] == 1, f"Expected 1 demoted, got {pc['demoted']}"
        assert pc["restored_tokens"] == 768, f"Expected 768 restored tokens, got {pc['restored_tokens']}"
        assert "RestoreLaneCache" in pc["reuse_paths"]
        assert len(pc["hit_events"]) == 2
        assert pc["hit_events"][0]["lane"] == 0 and pc["hit_events"][0]["tokens"] == 512
        assert pc["hit_events"][1]["lane"] == 1 and pc["hit_events"][1]["tokens"] == 256
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_restore_lane_cache_stats_parsing passed")

def test_deliberate_corruption_localization():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_LCP:L0 rank=0 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_LCP:L0 rank=1 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_LCP:L1 rank=0 h=2222222222222222 extra=lane=1 lcp=128 source=SNAP ledger=128 req=1 assigned_from=1
PG step=0 phase=PC_LCP:L1 rank=1 h=2222222222222222 extra=lane=1 lcp=128 source=SNAP ledger=128 req=1 assigned_from=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa
PG step=0 phase=PC_RESTORE:L1:gdn rank=0 h=bbbbbbbbbbbbbbbb extra=lane=1 kind=gdn len=100 hash=bbbb
PG step=0 phase=PC_RESTORE:L1:gdn rank=1 h=corrupted_hash11 extra=lane=1 kind=gdn len=100 hash=corrupted
PG step=0 phase=PC_TAIL:L1 rank=0 h=cccccccccccccccc extra=lane=1 from=128 to=256 t0=128 chunks=1
PG step=0 phase=PC_TAIL:L1 rank=1 h=dddddddddddddddd extra=lane=1 from=128 to=256 t0=128 chunks=1
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    events, steps, phases, ranks = parse_log(content.splitlines())
    recon = compute_reconciliation(events, steps, phases, ranks)
    assert recon["verdict"]["code"] == "FIRST_DIVERGENCE"
    assert recon["first_divergence"]["phase"] == "PC_RESTORE:L1:gdn", f"Expected localization to PC_RESTORE:L1:gdn, got {recon['first_divergence']['phase']}"
    print("✓ test_deliberate_corruption_localization passed")

def test_mtp_rewind_present_but_wrong():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_LCP:L0 rank=0 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_LCP:L0 rank=1 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa
PG step=0 phase=PC_RESTORE:L0:rewind_mtp rank=0 h=bbbbbbbbbbbbbbbb extra=lane=0 kind=rewind_mtp len=128 hash=bbbb
PG step=0 phase=PC_RESTORE:L0:rewind_mtp rank=1 h=cccccccccccccccc extra=lane=0 kind=rewind_mtp len=128 hash=cccc
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 1, f"Hash mismatch on rewind_mtp must FAIL, got exit {ret}"
        assert res["verdict"] == "FAIL"
        assert res["tail_predicate"] == "INPUTS-DIFFER:PC_RESTORE:L0:rewind_mtp"
        assert "R2_PARK_IMAGE_INCOMPLETE" in res["reading_rule"]
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_mtp_rewind_present_but_wrong passed")

def test_mtp_rewind_absent_on_mtp_lane():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_LCP:L0 rank=0 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0 mtp=1
PG step=0 phase=PC_LCP:L0 rank=1 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0 mtp=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa mtp=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa mtp=1
PG step=0 phase=PC_RESTORE:L0:ph rank=0 h=dddddddddddddddd extra=lane=0 kind=ph len=128 hash=dddd mtp=1
PG step=0 phase=PC_RESTORE:L0:ph rank=1 h=dddddddddddddddd extra=lane=0 kind=ph len=128 hash=dddd mtp=1
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 1, f"Missing rewind_mtp must FAIL, got exit {ret}"
        assert res["verdict"] == "FAIL"
        assert res["tail_predicate"] == "FAIL:PC_RESTORE:L0:MISSING_MTP_REWIND"
        assert "R2b_MTP_REWIND_BYPASSED" in res["reading_rule"]
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_mtp_rewind_absent_on_mtp_lane passed")

def test_step3a_mandatory_restore_clean():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_LCP:L0 rank=0 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0 mtp=1
PG step=0 phase=PC_LCP:L0 rank=1 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0 mtp=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa mtp=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa mtp=1
PG step=0 phase=PC_RESTORE:L0:tile_reset rank=0 h=bbbbbbbbbbbbbbbb extra=lane=0 kind=tile_reset len=128 hash=bbbb mtp=1
PG step=0 phase=PC_RESTORE:L0:tile_reset rank=1 h=bbbbbbbbbbbbbbbb extra=lane=0 kind=tile_reset len=128 hash=bbbb mtp=1
PG step=0 phase=PC_RESTORE:L0:rewind_text rank=0 h=dddddddddddddddd extra=lane=0 kind=rewind_text len=128 hash=dddd mtp=1
PG step=0 phase=PC_RESTORE:L0:rewind_text rank=1 h=dddddddddddddddd extra=lane=0 kind=rewind_text len=128 hash=dddd mtp=1
PG step=0 phase=PC_RESTORE:L0:rewind_mtp rank=0 h=ffffffffffffffff extra=lane=0 kind=rewind_mtp len=128 hash=ffff mtp=1
PG step=0 phase=PC_RESTORE:L0:rewind_mtp rank=1 h=ffffffffffffffff extra=lane=0 kind=rewind_mtp len=128 hash=ffff mtp=1
PG step=0 phase=PC_TAIL:L0 rank=0 h=2222222222222222 extra=lane=0 from=128 to=256 t0=128 chunks=1 mtp=1
PG step=0 phase=PC_TAIL:L0 rank=1 h=2222222222222222 extra=lane=0 from=128 to=256 t0=128 chunks=1 mtp=1
PG step=0 phase=PC_DECODE0:L0 rank=0 h=3333333333333333 extra=lane=0 tok=100 round=0 acc=1 mtp=1
PG step=0 phase=PC_DECODE0:L0 rank=1 h=3333333333333333 extra=lane=0 tok=100 round=0 acc=1 mtp=1
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 0, f"Mandatory MTP restore must PASS, got exit {ret}"
        assert res["verdict"] == "PASS"
        assert res["tail_predicate"] == "CLEAN"
        assert res["requests_passed"] == 1
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_step3a_mandatory_restore_clean passed")

def test_mtp_rewind_absent_multilane():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_LCP:L0 rank=0 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0 mtp=1
PG step=0 phase=PC_LCP:L0 rank=1 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0 mtp=1
PG step=0 phase=PC_LCP:L1 rank=0 h=1111111111111111 extra=lane=1 lcp=128 source=SNAP ledger=128 req=1 assigned_from=1 mtp=1
PG step=0 phase=PC_LCP:L1 rank=1 h=1111111111111111 extra=lane=1 lcp=128 source=SNAP ledger=128 req=1 assigned_from=1 mtp=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa mtp=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa mtp=1
PG step=0 phase=PC_RESTORE:L0:rewind_mtp rank=0 h=ffffffffffffffff extra=lane=0 kind=rewind_mtp len=128 hash=ffff mtp=1
PG step=0 phase=PC_RESTORE:L0:rewind_mtp rank=1 h=ffffffffffffffff extra=lane=0 kind=rewind_mtp len=128 hash=ffff mtp=1
PG step=0 phase=PC_RESTORE:L1:gdn rank=0 h=aaaaaaaaaaaaaaaa extra=lane=1 kind=gdn len=100 hash=aaaa mtp=1
PG step=0 phase=PC_RESTORE:L1:gdn rank=1 h=aaaaaaaaaaaaaaaa extra=lane=1 kind=gdn len=100 hash=aaaa mtp=1
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 1, f"Missing rewind_mtp on lane 1 must FAIL, got exit {ret}"
        assert res["verdict"] == "FAIL"
        assert res["tail_predicate"] == "FAIL:PC_RESTORE:L1:MISSING_MTP_REWIND"
        assert "R2b_MTP_REWIND_BYPASSED" in res["reading_rule"]
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_mtp_rewind_absent_multilane passed")

def test_per_rank_cross_rank_bucketing():
    content = """
listening on http://127.0.0.1:8000
PG step=0 phase=PC_RESTORE:L0:rewind_text rank=0 h=11111111 extra=lane=0 len=128
PG step=0 phase=PC_RESTORE:L0:rewind_text rank=1 h=11111111 extra=lane=0 len=128
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaa1111 extra=lane=0 len=128 per_rank=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=bbbb2222 extra=lane=0 len=128 per_rank=1
PG step=0 phase=PC_RESTORE:L0:rewind_mtp rank=0 h=33333333 extra=lane=0 len=128
PG step=0 phase=PC_RESTORE:L0:rewind_mtp rank=1 h=33333333 extra=lane=0 len=128
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    events, steps, phases, ranks = parse_log(content.splitlines())
    recon = compute_reconciliation(events, steps, phases, ranks)
    assert recon["verdict"]["code"] == "NO_DIVERGENCE_OBSERVED", f"Expected NO_DIVERGENCE, got {recon['verdict']}"
    gdn_row = [r for r in recon["results_table"] if "PC_RESTORE:L0:gdn" in r["phase"]][0]
    assert gdn_row["status"] == "KNOWN_BACKGROUND_DIVERGE"
    print("✓ test_per_rank_cross_rank_bucketing passed")

def test_per_rank_cross_arm_reconciliation():
    content_arm_on = """
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaa1111 extra=lane=0 len=128 per_rank=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=bbbb2222 extra=lane=0 len=128 per_rank=1
"""
    content_arm_off_matching = """
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaa1111 extra=lane=0 len=128 per_rank=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=bbbb2222 extra=lane=0 len=128 per_rank=1
"""
    content_arm_off_corrupted = """
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=ffff9999 extra=lane=0 len=128 per_rank=1
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=bbbb2222 extra=lane=0 len=128 per_rank=1
"""
    events_on, _, _, _ = parse_log(content_arm_on.splitlines())
    events_off_match, _, _, _ = parse_log(content_arm_off_matching.splitlines())
    events_off_corrupt, _, _, _ = parse_log(content_arm_off_corrupted.splitlines())

    recon_match = compute_cross_arm_reconciliation(events_on, events_off_match, rank=0)
    assert recon_match["verdict"]["code"] == "NO_DIVERGENCE_OBSERVED"
    assert recon_match["total_diverged"] == 0

    recon_corrupt = compute_cross_arm_reconciliation(events_on, events_off_corrupt, rank=0)
    assert recon_corrupt["verdict"]["code"] == "FIRST_DIVERGENCE"
    assert recon_corrupt["total_diverged"] == 1
    assert recon_corrupt["first_divergence"]["phase"] in ("PC_RESTORE:gdn", "PC_RESTORE:L0:gdn")
    print("✓ test_per_rank_cross_arm_reconciliation passed")

def test_cross_arm_lane_agnostic_matching():
    content_arm_a = """
PG step=3898 phase=PC_LCP:L0 rank=0 h=aaaa1111 extra=lane=0 lcp=0
PG step=3898 phase=PC_DECODE0:L0 rank=0 h=bbbb2222 extra=lane=0 tok=100
"""
    content_arm_b = """
PG step=3898 phase=PC_LCP:L1 rank=0 h=aaaa1111 extra=lane=1 lcp=0
PG step=3898 phase=PC_DECODE0:L1 rank=0 h=bbbb2222 extra=lane=1 tok=100
"""
    events_a, _, _, _ = parse_log(content_arm_a.splitlines())
    events_b, _, _, _ = parse_log(content_arm_b.splitlines())
    recon = compute_cross_arm_reconciliation(events_a, events_b, rank=0)
    assert recon["verdict"]["code"] == "NO_DIVERGENCE_OBSERVED"
    assert recon["total_pairs"] == 2
    assert recon["total_equal"] == 2
    print("✓ test_cross_arm_lane_agnostic_matching passed")

def test_mtp_t2_rewind_absent_on_mtp2_lane():
    content_fail = """
listening on http://127.0.0.1:8000
[tp2] batched decode: dispatched 2-lane batch (mtp=on k=2 lanes=2)
PG step=0 phase=PC_LCP:L0 rank=0 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0 mtp=2
PG step=0 phase=PC_LCP:L0 rank=1 h=1111111111111111 extra=lane=0 lcp=128 source=SNAP ledger=128 req=0 assigned_from=0 mtp=2
PG step=0 phase=PC_RESTORE:L0:gdn rank=0 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa mtp=2
PG step=0 phase=PC_RESTORE:L0:gdn rank=1 h=aaaaaaaaaaaaaaaa extra=lane=0 kind=gdn len=100 hash=aaaa mtp=2
PG step=0 phase=PC_RESTORE:L0:ph rank=0 h=dddddddddddddddd extra=lane=0 kind=ph len=128 hash=dddd mtp=2
PG step=0 phase=PC_RESTORE:L0:ph rank=1 h=dddddddddddddddd extra=lane=0 kind=ph len=128 hash=dddd mtp=2
HTTP/1.1 200 OK finish_reason=stop
[D2-SS-STATS] rounds=10 accepted=4 acc_rate=0.400 tok/round=1.40 gen=14 decode=0.50s decode_tps=28.0
"""
    with tempfile.NamedTemporaryFile("w+", delete=False) as f:
        f.write(content_fail)
        f.flush()
        f_path = f.name

    try:
        import io
        from contextlib import redirect_stdout
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            ret = evaluate_p1n1(f_path, as_json=True)
        import json
        res = json.loads(out_buf.getvalue())

        assert ret == 1, f"MTP T2 missing rewind_mtp must FAIL, got exit {ret}"
        assert res["verdict"] == "FAIL"
        assert res["tail_predicate"] == "FAIL:PC_RESTORE:L0:MISSING_MTP_REWIND"
        assert "R2b_MTP_REWIND_BYPASSED" in res["reading_rule"]
    finally:
        if os.path.exists(f_path): os.unlink(f_path)
    print("✓ test_mtp_t2_rewind_absent_on_mtp2_lane passed")

def main():
    print("=" * 70)
    print("RUNNING ZERO-GPU MULTIBATCH PREFIX CACHING TEST BATTERY (§9.4)")
    print("=" * 70)
    test_phase_ordering()
    test_two_lane_concurrency_survival()
    test_r1_demotion_counting()
    test_lcp_snap_above_park_demotes_to_gdnckpt()
    test_r2_routing_park_restore_mismatch()
    test_r3_routing_tail_prefill_divergence()
    test_r4_routing_mtp_round_divergence()
    test_r5_warmup_absorption()
    test_restore_lane_cache_stats_parsing()
    test_deliberate_corruption_localization()
    test_mtp_rewind_present_but_wrong()
    test_mtp_rewind_absent_on_mtp_lane()
    test_step3a_mandatory_restore_clean()
    test_mtp_rewind_absent_multilane()
    test_per_rank_cross_rank_bucketing()
    test_per_rank_cross_arm_reconciliation()
    test_cross_arm_lane_agnostic_matching()
    test_mtp_t2_rewind_absent_on_mtp2_lane()
    print("=" * 70)
    print("ALL ZERO-GPU TEST CELLS GREEN (0 GPU SECONDS USED)")
    print("=" * 70)
    return 0

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--contract", "--help", "-h"):
        print("EXIT-CONTRACT: 0=ALL_CELLS_PASSED; 1=TEST_ASSERTION_FAILED; 2=USAGE_OR_ENV_ERROR")
        print("PASS-SET: 0")
        sys.exit(0)
    sys.exit(main())
