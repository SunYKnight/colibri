/* tok_ids: tok.h's encoding of each line on stdin, for a test to hold against another tokenizer.
 *
 *   tok_ids <tokenizer.json> < cases
 *
 * A line is a text in hex (any bytes, newlines included); the answer is one line of space-separated ids, and a
 * line "DECODE <hex>" with what tok_decode gives back for them. The first line out names the pre-tokenizer
 * family tok_load detected. */
#define _GNU_SOURCE
#include "../tok.h"

static int unhex(int c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <tokenizer.json> < hex lines\n", argv[0]); return 2; }
    Tok T;
    tok_load(&T, argv[1]);
    printf("FAMILY deepseek=%d digits_right=%d o200k=%d tekken=%d kimi=%d gpt2=%d\n", T.deepseek,
           T.digits_right, T.o200k, T.tekken, T.kimi, T.gpt2);
    static char line[1 << 20], text[1 << 19], back[1 << 21];
    static int ids[1 << 19];
    while (fgets(line, sizeof line, stdin)) {
        int n = 0;
        for (int i = 0; line[i] && line[i + 1] && line[i] != '\n'; i += 2)
            text[n++] = (char)(unhex(line[i]) << 4 | unhex(line[i + 1]));
        int count = tok_encode(&T, text, n, ids, (int)(sizeof ids / sizeof ids[0]));
        for (int i = 0; i < count; i++) printf(i ? " %d" : "%d", ids[i]);
        int got = tok_decode(&T, ids, count, back, (int)sizeof back);
        printf("\nDECODE ");
        for (int i = 0; i < got; i++) printf("%02x", (unsigned char)back[i]);
        printf("\n");
    }
    tok_free(&T);
    return 0;
}
