#include "vcdParser.h"
#include "interParser.h"
#include "FileReader.h"
#include "Simulator.h"
#include "VCD.h"
#include "SAIF.h"



using namespace std;

#include <charconv>
#include <future>
#include <cstdlib>
#include <climits>
#include <cstdio>
#include <cstring>

static bool readTime(const char* token, tUnit& value) {
    const char* end = token + std::strlen(token);
    auto r = std::from_chars(token,end,value);
    return r.ec == std::errc{} && r.ptr == end;
}

int main(int argc, char** argv) try {
   tUnit dumpOn = 0, dumpOff = 0;
   if (argc!=6 || !readTime(argv[3],dumpOn) || !readTime(argv[4],dumpOff) || dumpOn>dumpOff) {
       std::fprintf(stderr,"expected IR VCD ON OFF SAIF with 0 <= ON <= OFF (decimal ps)\n");
       return 2;
   }
   if (dumpOff>=lastTick-UINT_MAX) {
       std::fprintf(stderr,"62-bit event time limit exceeded\n");
       return 2;
   }
   string outFileName(argv[5]);

   const char* flag=std::getenv("WAVE_OVERLAP");
   const bool overlap=!flag || std::strcmp(flag,"0")!=0;
   std::future<cudaError_t> warm;
   if (overlap) {
       try {
           warm=std::async(std::launch::async, [] {return cudaFree(nullptr);});
       } catch (const std::system_error&) { /* synchronous fallback */ }
   }
   if (!warm.valid() && cudaFree(nullptr)!=cudaSuccess) {
       std::fprintf(stderr,"CUDA context initialization failed\n");
       return 3;
   }
   FileReader vcdFile(argv[2]);
   FileReader interFile(argv[1], vcdFile.getFileEnd());

   Simulator simulator(dumpOff,dumpOn);
   interParser iParser(&simulator);
   char* interStopPtr = iParser.parseHeader(interFile.getPtr());

   iParser.prefetch(interStopPtr,static_cast<char*>(interFile.getFileEnd()));
   vcdParser vParser(iParser.getWireMgr(), dumpOff);
   vParser.on=dumpOn;
   vParser.reduceInputs=wave::pipelineMode()&2;
   vParser.mappedEnd = static_cast<char*>(vcdFile.getFileEnd());
   vParser.parseAll(vcdFile.getPtr());
   #ifdef TIME
      cout << "Done vcd Parser!" << endl;
   #endif

   if (warm.valid()) {
       const auto status=warm.get();
       if (status!=cudaSuccess) {
           std::fprintf(stderr,"CUDA initialization failed: %s\n",cudaGetErrorString(status));
           return 3;
       }
   }
   simulator.allocateDevice();
   iParser.uploadTables();
   SAIFprinter sprinter(dumpOn, dumpOff, outFileName, vParser.getSAFIHeader(), iParser.getTransC(),vParser.getModCounter());
   iParser.parseInst(interStopPtr, &sprinter);

   simulator.finishTail();
   simulator.cleanGPU();  // All-GPU inputs never encounter StartCPU.
   return 0;
} catch (const std::exception& err) {
    std::fprintf(stderr,"simulation error: %s\n",err.what());
    return 4;
}
