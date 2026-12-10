#include "Graph.hpp"
#include "Attention.hpp"
#include <cmath>
#include <iostream>
using namespace millie_vk;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");
 Graph g(0);
 for(auto name:{"attend","merge","batch_attend","batch_merge"})g.kernel(name,std::string(argv[1])+"/"+name+".spv");
 const uint32_t context=128,start=0,n=25,parts=(n+63)/64;
 std::vector<float>q(size_t(n)*6144);
 for(size_t i=0;i<q.size();i++)q[i]=sin(float(i)*.123f)*.3f;
 std::vector<uint8_t>kv(2ull*context*272);
 for(size_t i=0;i<kv.size()/34;i++){_Float16 scale=(_Float16)(i%13==0?.0000001f:.001f+float(i%7)*.003f);memcpy(kv.data()+i*34,&scale,2);for(int j=0;j<32;j++)kv[i*34+2+j]=uint8_t(int8_t(int((i*37+j*13)%255)-127));}
 auto qb=g.floats(q.size()),kb=g.allocate(kv.size()),out=g.floats(q.size());
 auto view=[&](Buffer b,size_t first,size_t count){b.offset+=first*4;b.size=count*4;return b;};
 g.upload(qb,q.data(),q.size()*4);g.upload(kb,kv.data(),kv.size());
 std::vector<float>single(q.size()),batched(q.size());
 // Per-token decode path.
 g.begin();
 for(uint32_t t=0;t<n;t++){
  auto partial=g.floats(size_t(parts)*24*257);
  g.dispatch("attend",{view(qb,size_t(t)*6144,6144),kb,kb,partial,partial},{start+t+1,context,start+t+1,parts,0,0},(parts+3)/4,24);
  g.dispatch("merge",{partial,partial,partial,view(out,size_t(t)*6144,6144)},{parts},2,24);
 }
 g.finish();g.download(out,single.data(),single.size()*4);g.release_temporaries();
 // Batched prefill path.
 std::vector<float>sentinel(q.size(),NAN);g.upload(out,sentinel.data(),sentinel.size()*4);
 g.begin();
 auto partial=g.floats(size_t(n)*24*parts*257);
 g.dispatch("batch_attend",{qb,kb,kb,partial,kb},{start+1,context,0,parts,0,0},(parts+3)/4,24,n);
 g.dispatch("batch_merge",{partial,partial,partial,out},{parts},2,24,n);
 g.finish();g.download(out,batched.data(),batched.size()*4);g.release_temporaries();
 double se=0,sr=0,mx=0;size_t diff=0;
 for(size_t i=0;i<q.size();i++){double d=batched[i]-single[i];se+=d*d;sr+=double(single[i])*single[i];mx=std::max(mx,std::abs(d));diff+=batched[i]!=single[i];}
 std::cout<<"n="<<n<<" rms="<<sqrt(se/std::max(sr,1e-30))<<" max="<<mx<<" diff="<<diff<<std::endl;
 if(!(sqrt(se/std::max(sr,1e-30))<1e-6))throw std::runtime_error("batch attention differs");
 return 0;
 }catch(std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
