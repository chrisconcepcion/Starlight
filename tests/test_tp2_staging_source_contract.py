#!/usr/bin/env python3
import pathlib,re,unittest,os
ROOT=pathlib.Path(os.environ.get('STARLIGHT_STAGING_SOURCE_ROOT',pathlib.Path(__file__).resolve().parents[1]))

def stripped(s):
 return re.sub(r'/\*.*?\*/|//[^\n]*','',s,flags=re.S)

class SourceBinding(unittest.TestCase):
 def setUp(self):
  self.engine=stripped((ROOT/'src/runtime/tp2/tp2_backend.cpp').read_text())
  self.recipe=stripped((ROOT/'src/runtime/tp2/tp2_staging_recipe.h').read_text())
  self.selector=stripped((ROOT/'src/runtime/tp2/dflash2_round.cu').read_text())
  self.append=stripped((ROOT/'src/runtime/tp2/dflash2_context_append.cu').read_text())
 def test_every_live_slot_is_the_same_ordered_dry_recipe(self):
  slots=lambda text:re.findall(r'tp2_stage_tensor\([^;]*?Tp2StageBuffer::(\w+)',text)
  main=slots(self.engine);hook=main[-3:]
  self.assertEqual(hook,['d2h_fused','d2h_cnt','d2h_pos'])
  live=main[:-3]+slots(self.selector)+hook+slots(self.append)
  body=self.recipe[self.recipe.index('void alloc_tp2_dflash_staging_demand'):]
  dry=re.findall(r'tp2_stage_tensor\([^;]*?Tp2StageBuffer::(\w+)',body)
  self.assertGreater(len(live),100)
  self.assertEqual(live,dry,'live allocation order/bindings diverge from the planner')
  cases=re.findall(r'case Tp2StageBuffer::(\w+):',self.recipe)
  self.assertEqual(set(cases),set(live))
  self.assertEqual(len(cases),len(set(cases)))
 def test_no_unplanned_new_raw_staging_site(self):
  names=re.findall(r'(\w+)\s*=\s*st\.staging\.alloc\(',self.engine)
  self.assertCountEqual(names,['mtp_read_ids','mtp_read_pos','mtp_read_ph','mtp_read_last',
   'mtp_ids','mtp_pos','ph_scratch','last_mh','pc_aff','pos_t','vc_t','rope_t','vvh_aff'])
  self.assertNotIn('state->staging.alloc(',self.engine)
  self.assertNotIn('st.staging.alloc_bytes(',self.engine)
 def test_transitive_selector_and_append_cannot_drift(self):
  lattice=self.selector[self.selector.index('void dflash2_build_lattice'):self.selector.index('for (int col = 0;')]
  self.assertNotIn('in.staging.alloc',lattice)
  self.assertIn('tp2_selector_workspace(in.staging,topk_ws_bytes)',lattice)
  self.assertIn('top_candidates_workspace_capacity_bytes(topk_v, cols)',lattice)
  self.assertIn('tp2_selector_workspace(arena,s.selector_workspace_bytes)',self.recipe)
  self.assertIn('top_candidates_workspace_capacity_bytes(head_rows,',self.engine)
  self.assertIn('selector_workspace_bytes=s.selector_workspace_bytes',(ROOT/'src/runtime/tp2/mtp_stage_set.h').read_text())
  self.assertNotIn('st.alloc(',self.append)
  self.assertIn('block<kTp2DFlashBlocks',self.recipe)
  self.assertIn('kBlocks==kTp2DFlashBlocks',self.selector)
  self.assertIn('D2Cfg::block_count==kTp2DFlashBlocks',self.append)
 def test_dflash_is_wired_to_the_capacity_branch(self):
  sizing=self.engine[self.engine.index('const std::size_t staging_bytes ='):]
  sizing=sizing[:sizing.index('auto state =')]
  self.assertIn('o.speculative_backend == starlight::SpeculativeBackend::DFlash2',sizing)
  self.assertIn('tp2_d2_mb_ring_stride',sizing)
  self.assertIn('o.vision, k_buf',sizing)
  self.assertIn('top_candidates_workspace_capacity_bytes',sizing)
 def test_dead_mtp_planes_are_never_allocated_for_dflash(self):
  for name in ('mb_prop','mb_head_in','mb_head_out'):
   self.assertRegex(self.recipe,r'case Tp2StageBuffer::'+name+r':\s*if \(!s\.mtp\) \{ return \{\}; \}')
 def test_hip_device_outputs_are_bound_to_the_callers_work_arena(self):
  expected={
   'src/runtime/tp2/dflash2_round.cu':1,
   'src/runtime/tp2/dflash2_round.h':1,
   'src/targets/qwen3_6/impl/runtime/dflash2_impl_amd.h':2,
  }
  found={}
  for path in (ROOT/'src').rglob('*'):
   if path.suffix not in ('.h','.cuh','.cpp','.cu'):continue
   count=len(re.findall(r'\bdflash2_select_device_round\s*\(',stripped(path.read_text())))
   if count:found[str(path.relative_to(ROOT))]=count
  self.assertEqual(found,expected,'new device-arm caller needs an arena ownership proof')
  amd=stripped((ROOT/'src/targets/qwen3_6/impl/runtime/dflash2_impl_amd.h').read_text())
  selects=list(re.finditer(r'runtime::tp2::DFlash2SelectInputs\{([^}]+)\}',amd))
  self.assertEqual(len(selects),3,'AMD selector entries need an arena ownership proof')
  self.assertEqual(len(re.findall(r'dflash2_select_device_round\(runtime::tp2::DFlash2SelectInputs\{',amd)),2)
  self.assertEqual(len(re.findall(r'dflash2_select_candidates\(runtime::tp2::DFlash2SelectInputs\{',amd)),1)
  for call in selects:
   self.assertRegex(call.group(1),r'\.staging\s*=\s*work\s*,')
   bindings=re.findall(r'\bwork\s*=\s*([^;]+);',amd[:call.start()])
   self.assertTrue(bindings)
   self.assertEqual(bindings[-1].strip(),'state.execution.work')
  arm=self.selector[self.selector.index('bool dflash2_select_device_round'):self.selector.index('void launch_dflash2_lookup')]
  raw=re.findall(r'out\.(\w+)\s*=\s*in\.staging\.alloc\(([^;]+)\);',arm)
  self.assertEqual([(name,re.sub(r'\s+','',shape)) for name,shape in raw],[
   ('drafts','DType::I32,{static_cast<std::int32_t>(lanes)*in.max_drafts}'),
   ('per_lane','DType::I32,{static_cast<std::int32_t>(lanes)}')])
  selector_tail=self.selector[self.selector.index('void dflash2_build_lattice'):]
  self.assertEqual(len(re.findall(r'in\.staging\.alloc(?:_bytes)?\(',selector_tail)),len(raw))
 def test_text_guard_is_registered_without_a_backend_gate(self):
  cmake=(ROOT/'tests/CMakeLists.txt').read_text()
  name='add_test(NAME starlight_tp2_staging_source_contract_cpu_test'
  self.assertEqual(cmake.count(name),1)
  guards=[]
  for line in cmake[:cmake.index(name)].splitlines():
   line=line.split('#',1)[0].strip()
   if re.match(r'if\s*\(',line,re.I):guards.append(line)
   elif re.match(r'endif\s*\(',line,re.I):guards.pop()
  self.assertEqual(guards,[],'pure text census must run on HIP as well as CUDA')
 def test_cell_uses_the_actual_engine_extension_policy(self):
  cell=stripped((ROOT/'tests/test_tp2_dflash_staging.cpp').read_text())
  offered=cell[cell.index('auto table='):cell.index('check(offered>')]
  self.assertIn('const int extra=extension_rows(kv,n,k,band);',offered)
  self.assertIn('policy::dflash2_stack_extension_tp2()',cell)
  self.assertIn('int(cfg.max_extra),room,band/n-(k+1)',cell)
  self.assertIn('starlight::targets::qwen3_6::kDFlashDecodeMaximumDrafts)-k',cell)
  self.assertIn('cfg.min_match==0 || cfg.max_extra==0',cell)
  self.assertIn('kv!=KvCacheStorage::Int4Group64 && n>1',cell)
  self.assertNotRegex(offered,r'min\s*\(\s*8\s*,')
  live=re.sub(r'\s+','',self.engine[self.engine.index('int tp2_d2_ext_extra'):self.engine.index('int tp2_d2_mb_ring_stride')])
  for term in ('runtime::schedule::dflash2_stack_extension_tp2()',
   'static_cast<int>(starlight::targets::qwen3_6::kDFlashDecodeMaximumDrafts)-o.mtp_k',
   'std::min<int>(static_cast<int>(cfg.max_extra),room)',
   'if(!int4&&lanes>1)', 'std::min(ext,share-(o.mtp_k+1))'):
   self.assertIn(term,live)
 def test_hook_uses_same_recipe_at_its_live_width(self):
  self.assertRegex(self.recipe,r's\.hook_columns\s*=\s*s\.capacity_width\s*\*\s*s\.lanes')
  self.assertIn('hook_staging_profile.hook_lanes = hook_nw',self.engine)
  self.assertIn('hook_staging_profile.hook_columns = hook_cols',self.engine)
  for name in ('d2h_fused','d2h_cnt','d2h_pos'):
   self.assertRegex(self.engine,r'Tp2StageBuffer::'+name+r', hook_staging_profile')

if __name__=='__main__':unittest.main()
