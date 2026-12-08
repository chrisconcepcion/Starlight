#include "runtime/tp2/mtp_stage_set.h"
#include "runtime/tp2/tp2_staging_recipe.h"
#include "targets/qwen3_6_27b/impl/variant.h"
#define STARLIGHT_QWEN36_VARIANT starlight::targets::qwen3_6_27b::detail::Variant
#define STARLIGHT_QWEN36_RUNTIME_NS dflash_staging_test_runtime
#include "targets/qwen3_6/impl/runtime/schedule_nv.h"
#undef STARLIGHT_QWEN36_RUNTIME_NS
#undef STARLIGHT_QWEN36_VARIANT
#include "serve/serves_table.h"
#include <iostream>
#include <cstdlib>
#include <algorithm>
using namespace starlight;
using namespace starlight::runtime::tp2;
namespace {
int failures=0, cells=0;
namespace policy = starlight::targets::qwen3_6::detail::dflash_staging_test_runtime::schedule;
int extension_rows(KvCacheStorage kv,int n,int k,int band){
 const auto cfg=policy::dflash2_stack_extension_tp2();
 if(cfg.min_match==0 || cfg.max_extra==0 || (kv!=KvCacheStorage::Int4Group64 && n>1))return 0;
 const int room=static_cast<int>(starlight::targets::qwen3_6::kDFlashDecodeMaximumDrafts)-k;
 return std::max(0,std::min({int(cfg.max_extra),room,band/n-(k+1)}));
}
void check(bool b,const char* what){if(!b){++failures;std::cerr<<"FAIL "<<what<<"\n";}}
struct RecordedArena {
 DeviceArena& arena; std::vector<ArenaTraceRecord> records; size_t depth=0;
 DeviceSpan alloc_bytes(size_t bytes,size_t align=256){
  DeviceSpan p=arena.alloc_bytes(bytes,align);
  records.push_back({ArenaTraceRecord::Kind::Alloc,arena.used(),bytes,0});return p;
 }
 Tensor alloc(DType type,std::initializer_list<int32_t> shape,size_t align=256){
  Tensor t=arena.alloc(type,shape,align);
  records.push_back({ArenaTraceRecord::Kind::Alloc,arena.used(),t.bytes(),0});return t;
 }
 struct Scope {
  RecordedArena& r; DeviceArena::Scope live;
  explicit Scope(RecordedArena& a):r(a),live(a.arena.scope()){
   r.records.push_back({ArenaTraceRecord::Kind::ScopeEnter,r.arena.used(),++r.depth,0});
  }
  ~Scope(){r.records.push_back({ArenaTraceRecord::Kind::ScopeExit,r.arena.used(),r.depth--,0});}
 };
 Scope scope(){return Scope(*this);}
};
template<class S> S capacity_shape(int n,int rows,int k,int capw,bool vision){
 S s{n,rows,k+1,512,4096,2,false};
 if constexpr(requires { s.batched_dflash; }){
  s.batched_dflash=true;s.verify_capacity=capw;s.vision=vision;s.boot_k_buf=k;
  s.selector_workspace_bytes=starlight::ops::dflash2::top_candidates_workspace_capacity_bytes(2*rows,kTp2DFlashBlock*n);
 }
 return s;
}
void demand_cell(int n,int rows,int k,int capw,bool vision,bool pair_live=false){
 Tp2StageProfile p{.lanes=n,.rows=rows,.proposal_rows=rows,.k=k,.k_buf=k,
   .width=k+1,.capacity_width=capw,.world=2,.vision=vision,
   .selector_workspace_bytes=starlight::ops::dflash2::top_candidates_workspace_capacity_bytes(2*rows,kTp2DFlashBlock*n)};
 const auto shape=capacity_shape<Tp2StagingShape>(n,rows,k,capw,vision);
 WorkspaceLayoutBuilder dry;dry.set_trace_enabled(pair_live);
 alloc_tp2_dflash_staging_demand(dry,p);
 const size_t need=dry.peak_bytes(256),cap=tp2_staging_arena_bytes(shape);
 check(cap>=need,"DFlash allocation demand exceeds capacity");
 check(cap==std::max(size_t(48)*1024*1024,need),"no unexplained reserve/slack term");
 if(pair_live){
  void* storage=nullptr;check(posix_memalign(&storage,256,cap)==0,"host backing");
  if(storage){DeviceArena live(DeviceSpan{storage,cap});
   RecordedArena recorded{live};
   try { alloc_tp2_dflash_staging_demand(recorded,p); }
   catch(const std::exception& e){check(false,e.what());}
   check((live.peak_used()+255)/256*256==need,"real allocator vs dry-run peak");
   const auto& want=dry.trace();const auto& got=recorded.records;
   check(got.size()==want.size(),"live/builder tuple count");
   for(size_t i=0;i<std::min(got.size(),want.size());++i)
    check(got[i].kind==want[i].kind && got[i].offset_bytes==want[i].offset_bytes && got[i].size_bytes==want[i].size_bytes,
      "live/builder allocation/scope tuple equality");
   check(live.used()<live.peak_used(),"hook scope rewinds");
   free(storage);
  }
 }
 ++cells;
}
}
int main(){
 { WorkspaceLayoutBuilder d;
   Tp2StageProfile p{.lanes=3,.rows=124160,.proposal_rows=20480,.k=7,.k_buf=7,
      .width=8,.capacity_width=12,.world=2};
   auto v=tp2_stage_tensor(d,Tp2StageBuffer::mb_vlog,p);
   check(v.ne[0]==124160 && v.ne[1]==12 && v.ne[2]==3,"verify capacity/domain shape");
   auto seed=tp2_stage_tensor(d,Tp2StageBuffer::d2_log,p);
   check(seed.ne[0]==124160 && seed.ne[1]==8 && seed.ne[2]==3,"seed nominal width/domain shape");
   for(auto slot:{Tp2StageBuffer::mb_prop,Tp2StageBuffer::mb_head_in,Tp2StageBuffer::mb_head_out})
    check(tp2_stage_tensor(d,slot,p).data==nullptr,"no unused MTP planes on DFlash");
   p.mtp=true;
   check(tp2_stage_tensor(d,Tp2StageBuffer::mb_prop,p).ne[0]==20480,"MTP proposal domain retained");
   auto head=tp2_stage_tensor(d,Tp2StageBuffer::mb_head_out,p);
   check(head.ne[0]==20480 && head.ne[1]==4,"MTP fixed-column head retained");
 }
 auto table=starlight::serve::serves_table();int offered=0;
 for(const auto& r:table["rows"]){
  if(r["cards"]!=2 || r["spec"]!="dflash2" || !r["serves"].get<bool>())continue;
  const int n=r["chats"];const bool vision=r["pictures"];
  const auto kv=*kv_cache_from_name(r["kv"].get<std::string>());
  for(int k=1;k<=15;++k){
   starlight::serve::ServesShape sh{2,"dflash2",kv,vision,n,k};
   if(starlight::serve::serves_shape_refusal(sh))continue;
   ++offered;
   for(int rows:{70656,124160})for(int band:{16,24}){
    const int extra=extension_rows(kv,n,k,band);
    check(extra>=0 && k+1+extra<=16,"actual extension respects decode room");
    demand_cell(n,rows,k,k+1+extra,vision);
   }
  }
 }
 check(offered>50,"non-vacuous full served-row census");
 { Tp2StageProfile p{.lanes=3,.rows=124160,.proposal_rows=124160,.k=7,.k_buf=7,
      .width=8,.capacity_width=8,.world=2,
      .selector_workspace_bytes=starlight::ops::dflash2::top_candidates_workspace_capacity_bytes(248320,24)};
   check(tp2_dflash_staging_demand_bytes(p)==50174464,"measured transitive selector peak");
 }
 {
  Tp2StageProfile one{.lanes=1,.rows=124160,.proposal_rows=124160,.k=7,.k_buf=7,
    .width=8,.capacity_width=16,.world=2,
    .selector_workspace_bytes=starlight::ops::dflash2::top_candidates_workspace_capacity_bytes(248320,kTp2DFlashBlock*1)};
  const size_t d1=tp2_dflash_staging_demand_bytes(one);
  check(d1==31762432,"one-lane k7 extension-armed demand");
  check(d1>=31683328,"one-lane k7 plan below the measured boot peak 31683328");
  Tp2StageProfile two{.lanes=2,.rows=124160,.proposal_rows=124160,.k=4,.k_buf=4,
    .width=5,.capacity_width=12,.world=2,
    .selector_workspace_bytes=starlight::ops::dflash2::top_candidates_workspace_capacity_bytes(248320,kTp2DFlashBlock*2)};
  const size_t d2=tp2_dflash_staging_demand_bytes(two);
  check(d2==41963776,"two-lane k4 extension-armed demand");
  check(d2>=41903872,"two-lane k4 plan below the measured boot peak 41903872");
 }
 for(int n:{1,2,3,4,5,6,8})for(int rows:{70656,124160})for(int k:{1,4,5,6,7,8,15})
  for(bool vision:{false,true})demand_cell(n,rows,k,k+1,vision);
 const auto wide=capacity_shape<Tp2StagingShape>(4,124160,6,7,false);
 check(tp2_staging_arena_bytes(wide)>48ULL*1024*1024,"wide DFlash is not fixed48");
 demand_cell(3,124160,7,8,false,true);demand_cell(3,124160,7,8,true,true);
 demand_cell(4,124160,6,7,false,true);
 demand_cell(4,124160,6,15,true);
 const int extra7=extension_rows(KvCacheStorage::Int4Group64,1,7,24);
 const int extra15=extension_rows(KvCacheStorage::Int4Group64,1,15,24);
 check(extra15>=0 && extra15<=1,"high policy still obeys 16-k room");
 std::cout<<"TP2 DFLASH STAGING: offered="<<offered<<" demand_cells="<<cells
          <<" extension_k7="<<extra7<<" extension_k15="<<extra15
          <<" failures="<<failures<<"\n";
 return failures?1:0;
}
