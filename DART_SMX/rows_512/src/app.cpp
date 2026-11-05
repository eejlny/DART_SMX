#include "graph.h"

softmax_rows_graph smax;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(void)
{
    smax.init();
    smax.run(NCALLS);
    smax.end();
    return 0;
}
#endif
