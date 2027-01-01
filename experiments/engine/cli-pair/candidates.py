"""Generate a matched synthetic GPU screen using the projection harness."""
from pathlib import Path

s = Path(__file__).with_name("projection.mm").read_text()
s = s.replace("    auto opts", """    for (NSString *file in @[@"partial", @"head"]) {
        NSString *path=[NSString stringWithFormat:@"crates/tetanus-cli/src/metal_decode/%@.metal",file];
        src=[src stringByAppendingFormat:@"\\n%@",[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error]];
    }
    auto opts""")
s = s.replace('auto scan=', '''bool head=c.rows==151936;
        auto variant=c.t>1 ? name : (head ? @"head_q6k" : (c.block==144 ? @"partial_q4k":@"partial_q6k"));
        auto scan=''').replace('newFunctionWithName:@"scan"', 'newFunctionWithName:variant')
s = s.replace("order+4", "order+2").replace("j<4", "j<2").replace("v==2?scan:p", "v?scan:p")
s = s.replace("v==1?0u:stride", "stride").replace('c.t==1 || v==2', 'c.t==1')
s = s.replace('for(unsigned i=0;i<c.reps;i++){', '''if (c.t>1) [enc setThreadgroupMemoryLength:v?16384:16 atIndex:0];
                unsigned share=v && (head || c.t>1) ? 4 : 1;
                unsigned threads=v && head ? 64:32*share;
                for(unsigned i=0;i<c.reps;i++){''')
s = s.replace('v==3?1:c.rows,v==2?1:(c.t+3)/4', 'c.rows/share,(c.t+3)/4').replace('MTLSizeMake(32,1,1)', 'MTLSizeMake(threads,1,1)')
s = s.replace('int order[]={0,1,2,3};', 'int order[]={0,1}; float saved[151936];')
s = s.replace('const char *names[]={"full","one_row","scan","one_group_row"};', '''const char *names[]={"original","candidate"};
                auto data=(float*)output.contents;
                for(unsigned k=0;k<c.rows*c.t;k++){
                    require(std::isfinite(data[k]));
                    if(!j) saved[k]=data[k];
                    else if(head || c.t>1) require(memcmp(data+k,saved+k,4)==0);
                    else require(fabs(saved[k]-data[k])<=0.0002*(1+fabs(saved[k])));
                }''')
s = s.replace('int order[]={0,1}; float saved[151936];','int order[]={0,1}; std::vector<float> saved(151936);').replace('saved+k','saved.data()+k')
import sys
if '--staging' not in sys.argv:
    s = s.replace("auto name =", "if(c.t==1 && c.rows!=151936) continue; auto name =")
    s = s.replace("c.rows,c.t,0", "c.rows,c.t,unsigned(c.t>1 && v)")
    s = s.replace("if (c.t>1) [enc setThreadgroupMemoryLength:v?16384:16 atIndex:0];","")
    s = s.replace("v && (head || c.t>1) ? 4 : 1","v ? (head ? 4 : 2) : 1").replace("64:32*share","64:32")
print('#include <vector>\n#include <cstring>\n'+s)
