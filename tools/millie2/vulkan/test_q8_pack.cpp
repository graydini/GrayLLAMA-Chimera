#include "Graph.hpp"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <cstring>
using namespace millie_vk;
static uint16_t half_bits(float v){_Float16 f=(_Float16)v;uint16_t h;memcpy(&h,&f,2);return h;}
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("SHADERS");
 Graph g(0);g.kernel("pack",std::string(argv[1])+"/q8_pack.spv");
 const uint32_t context=64,position=0,n=25;
 std::vector<float>x(size_t(n)*512);
 for(size_t i=0;i<x.size();i++)x[i]=sin(float(i)*.37f)*(1.f+float(i%7));
 auto in=g.floats(x.size()),out=g.allocate(size_t(2)*context*272);
 g.upload(in,x.data(),x.size()*4);g.zero(out);
 g.begin();g.dispatch("pack",{in,in,in,out},{context,position},n*2);g.finish();
 std::vector<uint8_t>actual(size_t(2)*context*272);g.download(out,actual.data(),actual.size());
 std::vector<uint8_t>expected(actual.size(),0);
 for(uint32_t h=0;h<2;h++)for(uint32_t t=0;t<n;t++)for(uint32_t block=0;block<8;block++){
  size_t at=(size_t(h)*context+position+t)*272+block*34;
  float amax=0;for(uint32_t j=0;j<32;j++)amax=std::max(amax,std::abs(x[(size_t(t)*2+h)*256+block*32+j]));
  float d=amax/127.f;float inv=d==0?0:1.f/d;
  uint16_t bits=half_bits(d);memcpy(expected.data()+at,&bits,2);
  for(uint32_t j=0;j<32;j++){float a=x[(size_t(t)*2+h)*256+block*32+j];float v=a*inv;int q=int(std::copysign(std::floor(std::abs(v)+.5f),v));expected[at+2+j]=uint8_t(int8_t(q));}
 }
 size_t diff=0;for(size_t i=0;i<actual.size();i++)diff+=actual[i]!=expected[i];
 std::cout<<"n="<<n<<" different_bytes="<<diff<<"/"<<actual.size()<<std::endl;
 for(size_t i=0;i<actual.size()&&diff;i++)if(actual[i]!=expected[i]){std::cout<<"first at "<<i<<" got "<<int(actual[i])<<" expected "<<int(expected[i])<<std::endl;break;}
 return diff?1:0;
 }catch(std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
