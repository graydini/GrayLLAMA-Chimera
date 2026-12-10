// dump the C-side dequant of one tensor region and a checksum, for cross-checking
// against the python reference decode.
#include "ggml.h"
#include "ggml-impl.h"
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s file.gguf tensor n_elems\n", argv[0]); return 1; }
    struct ggml_context * ctx = NULL;
    struct gguf_init_params p = { .no_alloc = true, .ctx = &ctx };
    struct gguf_context * g = gguf_init_from_file(argv[1], p);
    if (!g) { fprintf(stderr, "load failed\n"); return 1; }
    int64_t id = gguf_find_tensor(g, argv[2]);
    if (id < 0) { fprintf(stderr, "no tensor %s\n", argv[2]); return 1; }
    struct ggml_tensor * t = ggml_get_tensor(ctx, argv[2]);
    const size_t bytes = ggml_nbytes(t);

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    uint8_t * buf = malloc(bytes);
    const off_t off = (off_t) gguf_get_data_offset(g) + (off_t) gguf_get_tensor_offset(g, id);
    if (pread(fd, buf, bytes, off) != (ssize_t) bytes) { fprintf(stderr, "read failed\n"); return 1; }
    close(fd);
    size_t n = (size_t) atoll(argv[3]);
    float * out = malloc(n * sizeof(float));
    const struct ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float) { fprintf(stderr, "no to_float for type %d\n", (int) t->type); return 1; }
    printf("C off=%lld type=%d bytes:", (long long)((long long)gguf_get_data_offset(g)+(long long)gguf_get_tensor_offset(g,id)), (int)t->type);
    for (int i=0;i<32;i++) printf(" %d", (int)buf[i]);
    printf("\n");
    tr->to_float(buf, out, (int64_t) n);
    double sum = 0, absum = 0;
    for (size_t i = 0; i < n; ++i) { sum += out[i]; absum += fabsf(out[i]); }
    printf("type=%d n=%zu first8:", (int) t->type, n);
    for (int i = 0; i < 32; ++i) printf(" %.6g", out[i]);
    printf("\nsum=%.9g absum=%.9g\n", sum, absum);
    free(out); free(buf); gguf_free(g); ggml_free(ctx);
    return 0;
}