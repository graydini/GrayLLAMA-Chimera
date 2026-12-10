#include "Graph.hpp"
#include "PackedReference.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
static Buffer part(Buffer b,size_t offset,size_t count){b.offset+=offset*4;b.size=count*4;return b;}
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("Usage: test-batch-ple SHADERS");
 Graph g(0);
 for(auto n:{"ple","batch_ple"})g.kernel(n,std::string(argv[1])+"/"+n+".spv");
 g.begin();g.finish();g.release_temporaries();
 for(uint32_t n:{1,2,3,25}){
  std::vector<float> key(n*10240),query(n*10240),value(n*2560),past(9*10240),weight(4*10240);
  for(size_t i=0;i<key.size();i++)key[i]=bf_round(std::sin(float(i)*.011f)*.8f);
  for(size_t i=0;i<query.size();i++)query[i]=bf_round(std::cos(float(i)*.013f)*.8f);
  for(size_t i=0;i<value.size();i++)value[i]=bf_round(std::sin(float(i)*.017f)*.05f);
  for(size_t i=0;i<past.size();i++)past[i]=bf_round(std::cos(float(i)*.019f)*.02f);
  for(size_t i=0;i<weight.size();i++)weight[i]=bf_round(std::sin(float(i)*.023f)*.3f);
  auto upload=[&](const std::vector<float>&v){auto p=g.floats(v.size());g.upload(p,v.data(),v.size()*4);return p;};
  auto K=upload(key),Q=upload(query),V=upload(value),P=upload(past),W=upload(weight);
  auto gb=g.floats(n*10240),gs=g.floats(n*10240),ob=g.floats(n*10240),os=g.floats(n*10240);
  auto pb=g.floats(9*10240),ps=g.floats(9*10240);
  g.upload(pb,past.data(),past.size()*4);g.upload(ps,past.data(),past.size()*4);
  g.begin();
  g.dispatch("batch_ple",{K,Q,V,gb},{0},1,n);
  for(uint32_t t=0;t<n;t++)g.dispatch("ple",{part(K,t*10240,10240),part(Q,t*10240,10240),part(V,t*2560,2560),part(gs,t*10240,10240)},{0},1);
  g.finish();
  std::vector<float> hb(n*10240),hs(n*10240);g.download(gb,hb.data(),hb.size()*4);g.download(gs,hs.data(),hs.size()*4);
  if(hb!=hs){std::cerr<<"hb1="<<hb[10240]<<" hs0="<<hs[0]<<" hs1="<<hs[10240]<<" key1="<<key[10240]<<" key0="<<key[0]<<"\n";for(uint32_t h=0;h<4;h++)std::cerr<<"h"<<h<<" hb="<<hb[10240+h*2560]<<" hs="<<hs[10240+h*2560]<<" hs0="<<hs[h*2560]<<"\n";for(uint32_t t=0;t<n;t++)for(uint32_t h=0;h<4;h++){uint32_t bad=0;for(uint32_t j=0;j<2560;j++)if(hb[t*10240+h*2560+j]!=hs[t*10240+h*2560+j])bad++;if(bad)std::cerr<<"t="<<t<<" h="<<h<<" bad="<<bad<<"\n";}throw std::runtime_error("op0 mismatch at n="+std::to_string(n));}
  g.begin();
  g.dispatch("batch_ple",{K,gb,V,gb},{0},1,n);
  g.finish();
  auto seq=g.floats((n+9)*10240);
  g.begin();g.copy(pb,seq,9*10240*4);g.copy(gb,seq,n*10240*4,0,9*10240*4);
  g.dispatch("batch_ple",{K,gb,seq,ob,W},{1,10240},80,n);g.copy(seq,pb,9*10240*4,n*10240*4);
  for(uint32_t t=0;t<n;t++)g.dispatch("ple",{part(K,t*10240,10240),part(gb,t*10240,10240),part(gb,t*10240,10240),part(os,t*10240,10240),ps,part(W,0,4*10240)},{1,10240},80);
  g.finish();
  std::vector<float> rb(n*10240),rs(n*10240),sb(9*10240),ss(9*10240);
  g.download(ob,rb.data(),rb.size()*4);g.download(os,rs.data(),rs.size()*4);g.download(pb,sb.data(),sb.size()*4);g.download(ps,ss.data(),ss.size()*4);
  if(rb!=rs)throw std::runtime_error("op1 mismatch at n="+std::to_string(n));
  if(sb!=ss)throw std::runtime_error("state mismatch at n="+std::to_string(n));
  std::cout<<"n="<<n<<" exact\n";
 }
 std::cout<<"batch_ple exact\n";return 0;
}catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<std::endl;return 1;}}
