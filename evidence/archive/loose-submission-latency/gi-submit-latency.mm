#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <chrono>
#include <memory>
#include <cstdio>
#include <pthread.h>
#include <mach/mach_time.h>
using Clock=std::chrono::steady_clock;
double now() { static double s=[] {mach_timebase_info_data_t x;mach_timebase_info(&x);return 1e-9*x.numer/x.denom;}();return mach_absolute_time()*s; }
struct Feedback { std::atomic<bool> done{false}; double start=0,end=0; __strong NSError* error=nil; };
int main() { @autoreleasepool {
 auto device=MTLCreateSystemDefaultDevice(); NSError* error=nil;
 auto library=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void fill(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {float v=float(i);for(uint j=0;j<64;j++)v=sin(v);x[i]=v;}" options:nil error:&error];
 auto pipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"fill"] error:&error];
 if(!pipeline){fprintf(stderr,"%s\n",error.description.UTF8String);return 1;}
 auto buffer=[device newBufferWithLength:65536*4 options:MTLResourceStorageModeShared];
 auto queue=[device newCommandQueue]; auto event=[device newSharedEvent];uint64_t value=0;
 auto queue4=[device newMTL4CommandQueue]; auto command4=[device newCommandBuffer];auto allocator=[device newCommandAllocator];
 auto desc=[MTL4ArgumentTableDescriptor new];desc.maxBufferBindCount=1;auto table=[device newArgumentTableWithDescriptor:desc error:&error];[table setAddress:buffer.gpuAddress atIndex:0];
 auto rd=[MTLResidencySetDescriptor new];auto residency=[device newResidencySetWithDescriptor:rd error:&error];[residency addAllocation:buffer];[residency commit];[queue4 addResidencySet:residency];
 for(unsigned cycle=0;cycle<4;cycle++) {
  pthread_set_qos_class_self_np(cycle<2?QOS_CLASS_DEFAULT:QOS_CLASS_USER_INTERACTIVE,0);
  for(unsigned k=0;k<6;k++) { unsigned method=cycle%2?5-k:k;double wall=0,gpu=0,toGpu=0,fromGpu=0;
   for(unsigned i=0;i<120;i++) { @autoreleasepool {
    auto fb=std::make_shared<Feedback>();auto start=now();id<MTLCommandBuffer> command=nil;double commit=0;
    if(method<4) {
     command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];[encoder setComputePipelineState:pipeline];[encoder setBuffer:buffer offset:0 atIndex:0];[encoder dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[encoder endEncoding];
     if(method==2)[command addCompletedHandler:^(id<MTLCommandBuffer> c){fb->start=c.GPUStartTime;fb->end=c.GPUEndTime;fb->error=c.error;fb->done.store(true,std::memory_order_release);}];
     if(method==3)[command encodeSignalEvent:event value:++value];commit=now();[command commit];
     if(method==0)[command waitUntilCompleted];
     if(method==1){while(command.status<MTLCommandBufferStatusCompleted){} [command waitUntilCompleted];}
     if(method==2)while(!fb->done.load(std::memory_order_acquire)){}
     if(method==3){while(event.signaledValue<value){} }
    } else {
     [allocator reset];[command4 beginCommandBufferWithAllocator:allocator];auto encoder=[command4 computeCommandEncoder];[encoder setComputePipelineState:pipeline];[encoder setArgumentTable:table];[encoder dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[encoder endEncoding];[command4 endCommandBuffer];
     auto options=[MTL4CommitOptions new];[options addFeedbackHandler:^(id<MTL4CommitFeedback> f){fb->start=f.GPUStartTime;fb->end=f.GPUEndTime;fb->error=f.error;fb->done.store(true,std::memory_order_release);}];
     commit=now();[queue4 commit:&command4 count:1 options:options];
     if(method==4)while(!fb->done.load(std::memory_order_acquire)){}
     if(method==5){[queue4 signalEvent:event value:++value];while(event.signaledValue<value){} }
    }
    double returned=now();double a=0,b=0;
    if(method<4){[command waitUntilCompleted];a=command.GPUStartTime;b=command.GPUEndTime;}
    else {while(!fb->done.load(std::memory_order_acquire)){};a=fb->start;b=fb->end;if(fb->error){fprintf(stderr,"%s\n",fb->error.description.UTF8String);return 2;}}
    if(i>=20){wall+=returned-start;gpu+=b-a;toGpu+=a-commit;fromGpu+=returned-b;}
   }}
   printf("{\"cycle\":%u,\"method\":%u,\"wall_us\":%.3f,\"gpu_us\":%.3f,\"commit_to_gpu_us\":%.3f,\"gpu_to_return_us\":%.3f}\n",cycle,method,wall*1e4,gpu*1e4,toGpu*1e4,fromGpu*1e4);fflush(stdout);
  }
 }
}}
