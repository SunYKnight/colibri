/* Minimal glslc stand-in: compile one GLSL compute shader to SPIR-V.
 *
 * openSUSE (and other distros) ship libshaderc_shared.so.1 without the glslc
 * binary or the shaderc headers, which is enough to build the Vulkan backend
 * if you declare the entry points yourself. Usage matches the subset the
 * Makefile needs:
 *
 *   glslc_shim [-O] [-fshader-stage=compute] [--target-env=vulkan1.N] [-DNAME[=VALUE]]...
 *              <in.comp> -o <out.spv>
 *
 * #include "name" resolves next to the including file, as glslc's does.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *shc_compiler;
typedef void *shc_options;
typedef void *shc_result;

/* shaderc_include_result, laid out as libshaderc's header declares it */
typedef struct {
    const char *source_name;
    size_t source_name_length;
    const char *content;
    size_t content_length;
    void *user_data;
} shc_include;

static char *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    char *buf = NULL;
    long len = -1;
    if (f && fseek(f, 0, SEEK_END) == 0) len = ftell(f);
    if (len >= 0 && fseek(f, 0, SEEK_SET) == 0) buf = malloc((size_t)len + 1);
    if (buf && fread(buf, 1, (size_t)len, f) != (size_t)len) { free(buf); buf = NULL; }
    if (buf) { buf[len] = 0; *n = (size_t)len; }
    if (f) fclose(f);
    return buf;
}

/* libshaderc takes a failed lookup as a result with an empty name and the
 * error message as its content. */
static shc_include *resolve(void *user, const char *requested, int type, const char *requesting,
                            size_t depth) {
    shc_include *r = calloc(1, sizeof *r);
    static const char missing[] = "glslc_shim: include file not found";
    const char *slash = strrchr(requesting, '/');
    size_t dir = slash ? (size_t)(slash - requesting) + 1 : 0;
    char *path = r ? malloc(dir + strlen(requested) + 1) : NULL;
    char *body = NULL;
    size_t n = 0;
    if (path) {
        memcpy(path, requesting, dir);
        strcpy(path + dir, requested);
        body = read_file(path, &n);
    }
    if (body) {
        r->source_name = path; r->source_name_length = strlen(path);
        r->content = body; r->content_length = n;
    } else if (r) {
        free(path);
        r->source_name = ""; r->content = missing; r->content_length = sizeof missing - 1;
    }
    return r;
}

static void release(void *user, shc_include *r) {
    if (r && r->source_name_length) { free((char *)r->source_name); free((char *)r->content); }
    free(r);
}

int main(int argc, char **argv) {
    const char *in = NULL, *out = NULL, *defs[32];
    int ndefs = 0;
    unsigned minor = 1;   /* glslc's default would be 1.0, which rejects subgroupAdd */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
        else if (!strncmp(argv[i], "--target-env=vulkan1.", 21)) minor = (unsigned)atoi(argv[i] + 21);
        else if (!strncmp(argv[i], "-D", 2) && argv[i][2] && ndefs < 32) defs[ndefs++] = argv[i] + 2;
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

    size_t n = 0;
    char *src = read_file(in, &n);
    if (!src) { fprintf(stderr, "%s: cannot read\n", in); return 1; }

    /* The Makefile's --target-env picks the SPIR-V version (1.2 -> SPIR-V 1.5);
     * the -D macros select a shader's variant, as qmatmul_grp's GATE_UP does. */
    shc_options (*opt_init)(void) = dlsym(h, "shaderc_compile_options_initialize");
    void (*opt_env)(shc_options, int, unsigned) = dlsym(h, "shaderc_compile_options_set_target_env");
    void (*opt_def)(shc_options, const char *, size_t, const char *, size_t) =
        dlsym(h, "shaderc_compile_options_add_macro_definition");
    void (*opt_inc)(shc_options, shc_include *(*)(void *, const char *, int, const char *, size_t),
                    void (*)(void *, shc_include *), void *) =
        dlsym(h, "shaderc_compile_options_set_include_callbacks");
    if (!opt_init || !opt_env || !opt_inc || (ndefs && !opt_def)) {
        fprintf(stderr, "glslc_shim: libshaderc is missing the options entry points\n"); return 1; }
    shc_options opts = opt_init();
    opt_env(opts, 0 /* shaderc_target_env_vulkan */, (1u << 22) | (minor << 12));
    opt_inc(opts, resolve, release, NULL);
    for (int i = 0; i < ndefs; i++) {
        const char *eq = strchr(defs[i], '=');
        size_t nlen = eq ? (size_t)(eq - defs[i]) : strlen(defs[i]);
        const char *val = eq ? eq + 1 : "1";
        opt_def(opts, defs[i], nlen, val, strlen(val));
    }
    shc_result r = compile(init(), src, n, 2 /* shaderc_glsl_compute_shader */, in, "main", opts);
    if (status(r) != 0) { fprintf(stderr, "%s", errmsg ? errmsg(r) : "glsl error\n"); return 1; }

    FILE *o = fopen(out, "wb");
    if (!o) { perror(out); return 1; }
    if (fwrite(bytes(r), 1, len(r), o) != len(r)) { fprintf(stderr, "%s: short write\n", out); return 1; }
    fclose(o);
    return 0;
}
