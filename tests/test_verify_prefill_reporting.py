#!/usr/bin/env python3
import argparse
import ast
from pathlib import Path
import re
import unittest

ROOT=Path(__file__).resolve().parents[1]
DRIVER=ROOT/'tests/multi_gpu/tp2_decode.cpp'
FORMAT='prefill: %d tokens in %.3f ms (%.3f t/s %s)\\n'


def reports_both_requests(source):
    for name in ('stats','s2'):
        pattern=(r'std::printf\("'+re.escape(FORMAT)+r'",\s*'
                 +re.escape(name)+r'\.prompt_tokens,\s*'
                 +re.escape(name)+r'\.prefill_ms,\s*'
                 +re.escape(name)+r'\.prefill_tps,\s*'
                 +re.escape(name)+r'\.reused_prompt_tokens > 0 \? "effective cached" : "pp"\s*\);')
        if len(re.findall(pattern,source))!=1:
            return False
    return source.count(FORMAT)==2


def real_parser_and_gate():
    text=(ROOT/'tools/ops/run_verify_tests.sh').read_text()
    body=text.split("<<'PY'\n",1)[1].split('\nPY\n',1)[0]
    tree=ast.parse(body)
    parse=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prefill2')
    gate=next(n for n in tree.body if isinstance(n,ast.Assign) and any(
        isinstance(t,ast.Subscript) and isinstance(t.slice,ast.Constant)
        and t.slice.value=='prefix_skip_ok' for t in n.targets))
    ns={'re':re};exec(compile(ast.Module(body=[parse],type_ignores=[]),'<real-prefill-parser>','exec'),ns)
    def passes(on,off):
        scope={'m':{'prefix2_ms_on':on,'prefix2_ms_off':off}}
        exec(compile(ast.Module(body=[gate],type_ignores=[]),'<real-prefix-gate>','exec'),scope)
        return scope['m']['prefix_skip_ok']
    return ns['prefill2'],passes


class PrefillReportingTests(unittest.TestCase):
    def test_driver_reports_actual_stats_for_both_requests(self):
        self.assertTrue(reports_both_requests(DRIVER.read_text()),'actual first/second prefill stats not emitted')
    def test_missing_or_wrong_measurement_site_is_rejected(self):
        source=DRIVER.read_text()
        self.assertTrue(reports_both_requests(source))
        for before,after in [('stats.prefill_ms','0.0'),('s2.prefill_ms','stats.prefill_ms'),
                             ('s2.prefill_ms','s2.prefill_ms / 1000.0'),('stats.prefill_tps','0.0')]:
            with self.subTest(mutant=(before,after)):
                self.assertFalse(reports_both_requests(source.replace(before,after,1)))
    def test_real_parser_reads_second_not_first_request(self):
        parse,_=real_parser_and_gate()
        self.assertEqual(parse('prefill: 225 tokens in 450.000 ms (500.000 t/s pp)\n'
                               'prefill: 232 tokens in 25.125 ms (9233.000 t/s pp)\n'),(232,25.125))
    def test_missing_telemetry_stays_missing_and_red(self):
        parse,gate=real_parser_and_gate()
        self.assertEqual(parse('prompt2: 232 tokens\n[MB-PC-STATS] hits=1 restored_tokens=225\n'),(None,None))
        self.assertEqual(parse('prefill: 225 tokens in 450.000 ms\n'),(None,None))
        self.assertFalse(gate(None,None));self.assertFalse(gate(None,100.0));self.assertFalse(gate(10.0,None))
    def test_cached_effective_rate_never_becomes_prefill_throughput(self):
        text=(ROOT/'tools/ops/run_verify_tests.sh').read_text()
        tree=ast.parse(text.split("<<'PY'\n",1)[1].split('\nPY\n',1)[0])
        node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(
            isinstance(t,ast.Subscript) and isinstance(t.slice,ast.Constant)
            and t.slice.value=='pp_tps' for t in n.targets))
        scope={'m':{},'re':re,'pp_t':'prefill: 225 tokens in 230.462 ms (976.302 t/s pp)\n'
               'prefill: 225 tokens in 0.423 ms (531650.953 t/s effective cached)\n'}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<real-pp-parser>','exec'),scope)
        self.assertEqual(float(scope['m']['pp_tps']),976.302)
        source=DRIVER.read_text()
        self.assertFalse(reports_both_requests(source.replace('"effective cached" : "pp"','"pp" : "pp"',1)))
    def test_real_90_percent_floor_is_not_lowered(self):
        _,gate=real_parser_and_gate()
        self.assertTrue(gate(89.0,100.0));self.assertTrue(gate(90.0,100.0))
        self.assertFalse(gate(90.1,100.0));self.assertFalse(gate(100.0,100.0))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--driver',type=Path,default=DRIVER)
    args,remaining=ap.parse_known_args();DRIVER=args.driver
    unittest.main(argv=[__file__]+remaining)
