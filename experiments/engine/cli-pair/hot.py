"""Emit the controlled expanded-hot-row variant of projection.mm."""
from pathlib import Path

s = Path(__file__).with_name("projection.mm").read_text()
i = s.index("    auto lib =")
s = s[:i] + '''    auto hot = [src stringByReplacingOccurrencesOfString:@"if (Q4K) {\\n                q4k_lane_weights(block, lane, weights);\\n            } else {\\n                q6k_lane_weights(block, lane, weights);\\n            }" withString:@"for(uint g=0;g<8;g++) weights[g] = ((device const float *)row_bytes)[b*256+32*g+lane];"];
    require(![src isEqualToString:hot]);
    auto alt = [dev newLibraryWithSource:hot options:opts error:&error];
    require(alt != nil);
''' + s[i:]
s = s.replace('[lib newFunctionWithName:@"scan"]', '[alt newFunctionWithName:name]')
s = s.replace('j<4','j<2').replace('order+4','order+2').replace('int v=order[j];','int v=order[j]+1;')
s = s.replace('v==1?0u:stride','0u').replace('c.t==1 || v==2','c.t==1').replace('v==2?1:(c.t+3)/4','(c.t+3)/4')
s = s.replace('"one_row","scan"', '"packed_hot","expanded_hot"')
print(s)
