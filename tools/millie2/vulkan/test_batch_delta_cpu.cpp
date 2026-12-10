#include "Graph.hpp"
#include <cmath>
#include <algorithm>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");
 Graph g(0);g.kernel("delta",std::string(argv[1])+"/delta.spv");g.kernel("batch",std::string(argv[1])+"/batch_delta.spv");
 const uint32_t n=25;
 std::vector<float>q(size_t(n)*4096),v(size_t(n)*10240),gb(size_t(n)*96),state(48*128*128);
 for(size_t i=0;i<q.size();i++)q[i]=sin(float(i%8191)*.019f)*.03f;
 for(size_t i=0;i<v.size();i++)v[i]=sin(float(i%4093)*.037f);
 for(size_t i=0;i<state.size();i++)state[i]=cos(float(i%127)*.1f)*.01f;
 for(uint32_t t=0;t<n;t++)for(uint32_t h=0;h<48;h++){gb[t*96+h]=(h%7==0?1.f:h%11==0?.5f:.91f);gb[t*96+h+48]=(h%5==0?.1f:.4f);}
 auto upload=[&](const std::vector<float>&a){auto b=g.floats(a.size());g.upload(b,a.data(),a.size()*4);return b;};
 auto qb=upload(q),vb=upload(v),gbb=upload(gb),sb=upload(state),out=g.floats(size_t(n)*6144);
 std::vector<float>single(size_t(n)*6144),batched(single.size()),s0(state.size()),s1(state.size());
 auto view=[&](Buffer b,size_t first,size_t count){b.offset+=first*4;b.size=count*4;return b;};
 g.upload(sb,state.data(),state.size()*4);g.begin();
 for(uint32_t t=0;t<n;t++)g.dispatch("delta",{view(qb,size_t(t)*4096,4096),view(vb,size_t(t)*10240,10240),view(gbb,size_t(t)*96,96),view(out,size_t(t)*6144,6144),sb},{},32,48);
 g.finish();g.download(out,single.data(),single.size()*4);g.download(sb,s0.data(),s0.size()*4);g.release_temporaries();
 g.upload(sb,state.data(),state.size()*4);g.begin();
 g.dispatch("batch",{qb,vb,gbb,out,sb},{n},32,48);
 g.finish();g.download(out,batched.data(),batched.size()*4);g.download(sb,s1.data(),s1.size()*4);
 auto cmp=[&](const std::vector<float>&a,const std::vector<float>&b,const char*label){double se=0,sr=0,mx=0;size_t d=0;for(size_t i=0;i<a.size();i++){double x=a[i]-b[i];se+=x*x;sr+=double(b[i])*b[i];mx=std::max(mx,std::abs(x));d+=a[i]!=b[i];}double rms=sqrt(se/std::max(sr,1e-30));std::cout<<label<<" rms="<<rms<<" max="<<mx<<" diff="<<d<<"/"<<a.size()<<std::endl;return rms;};
 double r1=cmp(batched,single,"output");double r2=cmp(s1,s0,"state");
 if(!(r1<2e-6&&r2<1e-5))throw std::runtime_error("batch delta differs");
 return 0;
 }catch(std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
