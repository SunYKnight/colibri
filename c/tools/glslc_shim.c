/* Minimal glslc stand-in: compile one GLSL compute shader to SPIR-V.
 *
 * openSUSE (and other distros) ship libshaderc_shared.so.1 without the glslc
 * binary or the shaderc headers, which is enough to build the Vulkan backend
 * if you declare the four entry points yourself. Usage matches the subset the
 * Makefile needs:
 *
 *   glslc_shim [-O] [-fshader-stage=compute] <in.comp> -o <out.spv>
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *shc_compiler;
typedef void *shc_options;
typedef void *shc_result;

int main(int argc, char **argv) {
    const char *in = NULL, *out = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
        else if (argv[i][0] != '-') in = argv[i];
        /* -O, -fshader-stage=..., -Werror and friends are accepted and ignored:
         * the stage is fixed (compute) and optimization is the driver's job. */
    }
    if (!in || !out) { fprintf(stderr, "usage: glslc_shim <in.comp> -o <out.spv>\n"); return 2; }

    void *h = dlopen("libshaderc_shared.so.1", RTLD_NOW);
    if (!h) h = dlopen("libshaderc_shared.so", RTLD_NOW);
    if (!h) { fprintf(stderr, "glslc_shim: %s\n", dlerror()); return 1; }

    shc_compiler (*init)(void) = dlsym(h, "shaderc_compiler_initialize");
    shc_result (*compile)(shc_compiler, const char *, size_t, int, const char *,
                          const char *, shc_options) = dlsym(h, "shaderc_compile_into_spv");
    int (*status)(shc_result) = dlsym(h, "shaderc_result_get_compilation_status");
    const char *(*errmsg)(shc_result) = dlsym(h, "shaderc_result_get_error_message");
    size_t (*len)(shc_result) = dlsym(h, "shaderc_result_get_length");
    const char *(*bytes)(shc_result) = dlsym(h, "shaderc_result_get_bytes");
    if (!init || !compile || !status || !len || !bytes) {
        fprintf(stderr, "glslc_shim: libshaderc is missing the C entry points\n"); return 1; }

    FILE *f = fopen(in, "rb");
    if (!f) { perror(in); return 1; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *src = malloc((size_t)n + 1);
    if (!src || fread(src, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "%s: short read\n", in); return 1; }
    src[n] = 0;
    fclose(f);

    /* Subgroup arithmetic needs SPIR-V 1.3, i.e. a Vulkan 1.1 target env;
     * shaderc otherwise defaults to Vulkan 1.0 and rejects subgroupAdd. */
    shc_options (*opt_init)(void) = dlsym(h, "shaderc_compile_options_initialize");
    void (*opt_env)(shc_options, int, unsigned) = dlsym(h, "shaderc_compile_options_set_target_env");
    shc_options opts = NULL;
    if (opt_init && opt_env) {
        opts = opt_init();
        opt_env(opts, 0 /* shaderc_target_env_vulkan */, (1u << 22) | (1u << 12));  /* 1.1 */
    }
    shc_result r = compile(init(), src, (size_t)n, 2 /* shaderc_glsl_compute_shader */,
                           in, "main", opts);
    if (status(r) != 0) { fprintf(stderr, "%s", errmsg ? errmsg(r) : "glsl error\n"); return 1; }

    FILE *o = fopen(out, "wb");
    if (!o) { perror(out); return 1; }
    if (fwrite(bytes(r), 1, len(r), o) != len(r)) { fprintf(stderr, "%s: short write\n", out); return 1; }
    fclose(o);
    return 0;
}
