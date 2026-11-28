/* vaxrun.c -- Llama-2 transformer inference in C89, for OpenVMS VAX (and anything else).
 *
 * Port of Andrej Karpathy's llama2.c run.c (MIT License, Copyright (c) 2023 Andrej).
 * Changes for VAX/VMS and 1980s-era compilers:
 *   - C89: declarations at block start, no // comments, no designated initialisers
 *   - no mmap: the checkpoint is read into malloc'd memory
 *   - no 64-bit integers (VAX C has none): 32-bit xorshift RNG
 *   - weights are IEEE-754 little-endian floats; on VAX they are converted to
 *     F_floating at load time (exponent rebias + 16-bit word swap)
 *   - exp() arguments are clamped: VAX traps on floating overflow
 *   - double-precision libm calls only (no expf/sqrtf in older C libraries)
 *   - timing via clock() (CPU) and time() (wall)
 *   - optional int8 weights (VQ8 files from scripts/quantize.py): llama2.c runq.c-style
 *     group quantization with integer dot products; embedding rows dequantized on demand
 *   - the KV cache is sized for the requested number of steps, not the full context
 *
 * Usage: vaxrun checkpoint.{bin,vq8} [-t temp] [-p topp] [-s seed] [-n steps] [-i prompt] [-z tokenizer]
 */

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <time.h>
#include <math.h>
#include <string.h>

#if defined(__VAX) || defined(vax) || defined(__vax__)
#define VAX_FLOAT 1
#endif

/* ------------------------------------------------------------------------ */
/* Transformer model */

typedef struct {
    int dim;        /* transformer dimension */
    int hidden_dim; /* for ffn layers */
    int n_layers;   /* number of layers */
    int n_heads;    /* number of query heads */
    int n_kv_heads; /* number of key/value heads */
    int vocab_size; /* vocabulary size */
    int seq_len;    /* max sequence length */
} Config;

/* the weight matrices, indexed so float and int8 models share one forward() */
#define T_EMB 0  /* (vocab_size, dim) token embedding */
#define T_WQ  1  /* (layer, dim, dim) */
#define T_WK  2  /* (layer, kv_dim, dim) */
#define T_WV  3  /* (layer, kv_dim, dim) */
#define T_WO  4  /* (layer, dim, dim) */
#define T_W1  5  /* (layer, hidden_dim, dim) */
#define T_W2  6  /* (layer, dim, hidden_dim) */
#define T_W3  7  /* (layer, hidden_dim, dim) */
#define T_CLS 8  /* (vocab_size, dim) classifier */
#define NTENSORS 9

/* int8 matrix (rows of length n) or vector: each row is split into groups of gs
 * values (the last group of a row may be shorter) with one float scale per group */
typedef struct {
    signed char *q;
    float *s;
    long rows;
    int n, ng; /* row length, groups per row */
} QTensor;

typedef struct {
    float *rms_att_weight;        /* (layer, dim) */
    float *rms_ffn_weight;        /* (layer, dim) */
    float *rms_final_weight;      /* (dim,) */
    float *fw[NTENSORS];          /* float model: matrices */
    QTensor qw[NTENSORS];         /* int8 model: matrices */
} TransformerWeights;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    float *key_cache;   /* (layer, cache_len, kv_dim) */
    float *value_cache; /* (layer, cache_len, kv_dim) */
    QTensor xq;         /* int8 model: quantized input to the current matmul */
    int cache_len;      /* positions the KV cache holds */
} RunState;

typedef struct {
    Config config;
    TransformerWeights weights;
    RunState state;
    float *data;     /* float model: all weights, read from the checkpoint */
    long file_size;
    int quantized;   /* 1 for VQ8 int8 checkpoints */
    int gs;          /* int8 group size */
} Transformer;

static long bytes_allocated = 0;

static void *xcalloc(long n, long size)
{
    void *p = calloc((size_t)n, (size_t)size);
    if (p == NULL) {
        fprintf(stderr, "calloc of %ld bytes failed (%ld already allocated)\n", n * size, bytes_allocated);
        exit(EXIT_FAILURE);
    }
    bytes_allocated += n * size;
    return p;
}

void malloc_run_state(RunState *s, Config *p, int cache_len, int gs)
{
    long kv_dim = ((long)p->dim * p->n_kv_heads) / p->n_heads;
    int maxn = p->dim > p->hidden_dim ? p->dim : p->hidden_dim;
    s->cache_len = cache_len;
    s->x = (float *)xcalloc(p->dim, sizeof(float));
    s->xb = (float *)xcalloc(p->dim, sizeof(float));
    s->xb2 = (float *)xcalloc(p->dim, sizeof(float));
    s->hb = (float *)xcalloc(p->hidden_dim, sizeof(float));
    s->hb2 = (float *)xcalloc(p->hidden_dim, sizeof(float));
    s->q = (float *)xcalloc(p->dim, sizeof(float));
    s->key_cache = (float *)xcalloc((long)p->n_layers * cache_len * kv_dim, sizeof(float));
    s->value_cache = (float *)xcalloc((long)p->n_layers * cache_len * kv_dim, sizeof(float));
    s->att = (float *)xcalloc((long)p->n_heads * cache_len, sizeof(float));
    s->logits = (float *)xcalloc(p->vocab_size, sizeof(float));
    s->xq.q = NULL; s->xq.s = NULL;
    if (gs > 0) {
        s->xq.q = (signed char *)xcalloc(maxn, 1);
        s->xq.s = (float *)xcalloc((maxn + gs - 1) / gs, sizeof(float));
    }
}

void free_run_state(RunState *s)
{
    free(s->x); free(s->xb); free(s->xb2); free(s->hb); free(s->hb2);
    free(s->q); free(s->att); free(s->logits); free(s->key_cache); free(s->value_cache);
    free(s->xq.q); free(s->xq.s);
}

void map_weights(TransformerWeights *w, Config *p, float *ptr, int shared_weights)
{
    long head_size = p->dim / p->n_heads;
    long n_layers = p->n_layers;
    long dim = p->dim;
    w->fw[T_EMB] = ptr;
    ptr += (long)p->vocab_size * dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * dim;
    w->fw[T_WQ] = ptr;
    ptr += n_layers * dim * (p->n_heads * head_size);
    w->fw[T_WK] = ptr;
    ptr += n_layers * dim * (p->n_kv_heads * head_size);
    w->fw[T_WV] = ptr;
    ptr += n_layers * dim * (p->n_kv_heads * head_size);
    w->fw[T_WO] = ptr;
    ptr += n_layers * (p->n_heads * head_size) * dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * dim;
    w->fw[T_W1] = ptr;
    ptr += n_layers * dim * p->hidden_dim;
    w->fw[T_W2] = ptr;
    ptr += n_layers * p->hidden_dim * dim;
    w->fw[T_W3] = ptr;
    ptr += n_layers * dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += dim;
    ptr += p->seq_len * head_size / 2; /* skip legacy freq_cis_real */
    ptr += p->seq_len * head_size / 2; /* skip legacy freq_cis_imag */
    w->fw[T_CLS] = shared_weights ? w->fw[T_EMB] : ptr;
}

/* Convert n IEEE-754 single floats (as read from a little-endian file) in place.
 * On VAX this produces F_floating; elsewhere it is a no-op. */
void ieee_to_native(float *f, long n)
{
#ifdef VAX_FLOAT
    unsigned long *u = (unsigned long *)f;
    long i;
    for (i = 0; i < n; i++) {
        unsigned long x = u[i];
        unsigned long e = (x >> 23) & 0xff;
        if (e == 0) {
            x = 0;                          /* zero, -0 and denormals -> true zero */
        } else if (e >= 254) {
            x = (x & 0x80000000UL) | 0x7fffffffUL; /* too big / inf / nan -> max magnitude */
        } else {
            x += 2UL << 23;                 /* rebias: IEEE 1.f*2^(e-127) == VAX 0.1f*2^(e+2-128) */
        }
        u[i] = ((x >> 16) & 0xffffUL) | ((x & 0xffffUL) << 16); /* PDP-11 word order */
    }
#else
    (void)f; (void)n;
#endif
}

#define VQ8_MAGIC 0x31385156 /* "VQ81" */

static void read_or_die(void *buf, long size, long n, FILE *file, char *what)
{
    long got = (long)fread(buf, (size_t)size, (size_t)n, file);
    if (got != n) {
        fprintf(stderr, "short read of %s: %ld of %ld items\n", what, got, n);
        exit(EXIT_FAILURE);
    }
}

static float *read_floats(FILE *file, long n, char *what)
{
    float *f = (float *)xcalloc(n, sizeof(float));
    read_or_die(f, sizeof(float), n, file, what);
    ieee_to_native(f, n);
    return f;
}

static void read_qtensor(QTensor *t, FILE *file, long rows, int n, int gs, char *what)
{
    t->rows = rows;
    t->n = n;
    t->ng = (n + gs - 1) / gs;
    t->q = (signed char *)xcalloc(rows * n, 1);
    read_or_die(t->q, 1, rows * n, file, what);
    t->s = read_floats(file, rows * t->ng, what);
}

/* int8 checkpoint written by scripts/quantize.py (layout documented there) */
void read_vq8(FILE *file, Transformer *t)
{
    Config *p = &t->config;
    TransformerWeights *w = &t->weights;
    int hdr[10];
    long L, kv_dim;
    int gs, shared;

    read_or_die(hdr, sizeof(int), 10, file, "header");
    gs = (int)hdr[1];
    p->dim = (int)hdr[2]; p->hidden_dim = (int)hdr[3]; p->n_layers = (int)hdr[4];
    p->n_heads = (int)hdr[5]; p->n_kv_heads = (int)hdr[6]; p->vocab_size = (int)hdr[7];
    p->seq_len = (int)hdr[8];
    shared = (int)hdr[9];
    t->quantized = 1;
    t->gs = gs;
    L = p->n_layers;
    kv_dim = ((long)p->dim * p->n_kv_heads) / p->n_heads;

    w->rms_att_weight = read_floats(file, L * p->dim, "rms_att");
    w->rms_ffn_weight = read_floats(file, L * p->dim, "rms_ffn");
    w->rms_final_weight = read_floats(file, p->dim, "rms_final");
    read_qtensor(&w->qw[T_EMB], file, p->vocab_size, p->dim, gs, "tok_emb");
    read_qtensor(&w->qw[T_WQ], file, L * p->dim, p->dim, gs, "wq");
    read_qtensor(&w->qw[T_WK], file, L * kv_dim, p->dim, gs, "wk");
    read_qtensor(&w->qw[T_WV], file, L * kv_dim, p->dim, gs, "wv");
    read_qtensor(&w->qw[T_WO], file, L * p->dim, p->dim, gs, "wo");
    read_qtensor(&w->qw[T_W1], file, L * p->hidden_dim, p->dim, gs, "w1");
    read_qtensor(&w->qw[T_W2], file, L * p->dim, p->hidden_dim, gs, "w2");
    read_qtensor(&w->qw[T_W3], file, L * p->hidden_dim, p->dim, gs, "w3");
    if (shared) w->qw[T_CLS] = w->qw[T_EMB];
    else read_qtensor(&w->qw[T_CLS], file, p->vocab_size, p->dim, gs, "wcls");
}

void read_checkpoint(char *checkpoint, Transformer *t)
{
    Config *config = &t->config;
    FILE *file;
    long nfloats, got;
    int magic;
    int shared_weights;

    t->quantized = 0;
    t->gs = 0;
    t->data = NULL;
    file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }
    fseek(file, 0L, SEEK_END);
    t->file_size = ftell(file);
    fseek(file, 0L, SEEK_SET);
    if (fread(&magic, sizeof(int), 1, file) != 1) { fprintf(stderr, "bad header\n"); exit(EXIT_FAILURE); }
    fseek(file, 0L, SEEK_SET);
    if (magic == VQ8_MAGIC) {
        read_vq8(file, t);
        fclose(file);
        return;
    }
    if (fread(config, sizeof(Config), 1, file) != 1) { fprintf(stderr, "bad header\n"); exit(EXIT_FAILURE); }
    /* negative vocab size signals unshared weights */
    shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);
    nfloats = (t->file_size - (long)sizeof(Config)) / (long)sizeof(float);
    t->data = (float *)xcalloc(nfloats, sizeof(float));
    got = (long)fread(t->data, sizeof(float), (size_t)nfloats, file);
    fclose(file);
    if (got < nfloats) {
        fprintf(stderr, "short read: %ld of %ld floats\n", got, nfloats);
        exit(EXIT_FAILURE);
    }
    ieee_to_native(t->data, nfloats);
    map_weights(&t->weights, config, t->data, shared_weights);
}

void build_transformer(Transformer *t, char *checkpoint_path)
{
    read_checkpoint(checkpoint_path, t);
}

void free_transformer(Transformer *t)
{
    TransformerWeights *w = &t->weights;
    int i;
    if (t->quantized) {
        free(w->rms_att_weight); free(w->rms_ffn_weight); free(w->rms_final_weight);
        for (i = 0; i < T_CLS; i++) { free(w->qw[i].q); free(w->qw[i].s); }
        if (w->qw[T_CLS].q != w->qw[T_EMB].q) { free(w->qw[T_CLS].q); free(w->qw[T_CLS].s); }
    } else {
        free(t->data);
    }
    free_run_state(&t->state);
}

/* ------------------------------------------------------------------------ */
/* neural net blocks */

/* exp() that cannot overflow or underflow-trap on VAX (F/D_floating max ~1.7e38) */
static double safe_exp(double x)
{
    if (x > 80.0) x = 80.0;
    if (x < -80.0) return 0.0;
    return exp(x);
}

void rmsnorm(float *o, float *x, float *weight, int size)
{
    float ss = 0.0f;
    int j;
    for (j = 0; j < size; j++) ss += x[j] * x[j];
    ss /= size;
    ss += 1e-5f;
    ss = (float)(1.0 / sqrt((double)ss));
    for (j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

void softmax(float *x, int size)
{
    float max_val = x[0], sum = 0.0f;
    int i;
    for (i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    for (i = 0; i < size; i++) {
        x[i] = (float)safe_exp((double)(x[i] - max_val));
        sum += x[i];
    }
    for (i = 0; i < size; i++) x[i] /= sum;
}

/* W (d,n) @ x (n,) -> xout (d,) */
void matmul(float *xout, float *x, float *w, int n, int d)
{
    int i, j;
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        float *row = w + (long)i * n;
        for (j = 0; j < n; j++) val += row[j] * x[j];
        xout[i] = val;
    }
}

/* quantize x (n,) into groups of gs int8 values, one scale per group */
void quantize(QTensor *qx, float *x, int n, int gs)
{
    int g, j, j0, j1;
    for (g = 0, j0 = 0; j0 < n; g++, j0 += gs) {
        float wmax = 0.0f, scale, v;
        j1 = j0 + gs < n ? j0 + gs : n;
        for (j = j0; j < j1; j++) {
            v = x[j] < 0 ? -x[j] : x[j];
            if (v > wmax) wmax = v;
        }
        scale = wmax / 127.0f;
        qx->s[g] = scale;
        if (scale == 0.0f) {            /* VAX traps on divide by zero */
            for (j = j0; j < j1; j++) qx->q[j] = 0;
            continue;
        }
        for (j = j0; j < j1; j++) {
            v = x[j] / scale;           /* in [-127, 127]; round half away from zero */
            qx->q[j] = (signed char)(v < 0 ? -(int)(0.5f - v) : (int)(v + 0.5f));
        }
    }
    qx->n = n;
}

/* rows [row0, row0+d) of int8 W, times int8 x -> xout (d,).  Integer dot products
 * within each group; one float multiply-add per group. */
void matmul_q(float *xout, QTensor *x, QTensor *w, long row0, int d, int gs)
{
    int n = w->n, ng = w->ng;
    int i, g, j, j1;
    for (i = 0; i < d; i++) {
        signed char *row = w->q + (row0 + i) * n;
        float *ws = w->s + (row0 + i) * ng;
        float val = 0.0f;
        for (g = 0, j = 0; g < ng; g++) {
            long ival = 0;
            j1 = j + gs < n ? j + gs : n;
            for (; j < j1; j++) ival += (int)row[j] * (int)x->q[j];
            val += (float)ival * ws[g] * x->s[g];
        }
        xout[i] = val;
    }
}

/* layer l's slice of weight matrix `which` (d rows of length n) times x -> xout */
void linear(Transformer *t, float *xout, float *x, int which, long l, int n, int d)
{
    if (t->quantized) {
        quantize(&t->state.xq, x, n, t->gs);
        matmul_q(xout, &t->state.xq, &t->weights.qw[which], l * d, d, t->gs);
    } else {
        matmul(xout, x, t->weights.fw[which] + l * d * n, n, d);
    }
}

/* token's embedding row -> x (dim,) */
void embed(Transformer *t, float *x, int token)
{
    int dim = t->config.dim, j;
    if (t->quantized) {
        QTensor *e = &t->weights.qw[T_EMB];
        signed char *q = e->q + (long)token * dim;
        float *s = e->s + (long)token * e->ng;
        for (j = 0; j < dim; j++) x[j] = q[j] * s[j / t->gs];
    } else {
        memcpy(x, t->weights.fw[T_EMB] + (long)token * dim, dim * sizeof(float));
    }
}

float *forward(Transformer *transformer, int token, int pos)
{
    Config *p = &transformer->config;
    TransformerWeights *w = &transformer->weights;
    RunState *s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    long l, loff;
    int i, h, t, vi;

    embed(transformer, x, token);

    for (l = 0; l < p->n_layers; l++) {
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);

        loff = l * s->cache_len * kv_dim;
        s->k = s->key_cache + loff + (long)pos * kv_dim;
        s->v = s->value_cache + loff + (long)pos * kv_dim;

        linear(transformer, s->q, s->xb, T_WQ, l, dim, dim);
        linear(transformer, s->k, s->xb, T_WK, l, dim, kv_dim);
        linear(transformer, s->v, s->xb, T_WV, l, dim, kv_dim);

        /* RoPE relative positional encoding */
        for (i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            double freq = 1.0 / pow(10000.0, head_dim / (double)head_size);
            double val = pos * freq;
            float fcr = (float)cos(val);
            float fci = (float)sin(val);
            int rotn = i < kv_dim ? 2 : 1;
            for (vi = 0; vi < rotn; vi++) {
                float *vec = vi == 0 ? s->q : s->k;
                float v0 = vec[i];
                float v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        /* multihead attention */
        for (h = 0; h < p->n_heads; h++) {
            float *q = s->q + h * head_size;
            float *att = s->att + (long)h * s->cache_len;
            float *xb = s->xb + h * head_size;
            float scale = (float)(1.0 / sqrt((double)head_size));
            for (t = 0; t <= pos; t++) {
                float *k = s->key_cache + loff + (long)t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (i = 0; i < head_size; i++) score += q[i] * k[i];
                att[t] = score * scale;
            }
            softmax(att, pos + 1);
            memset(xb, 0, head_size * sizeof(float));
            for (t = 0; t <= pos; t++) {
                float *v = s->value_cache + loff + (long)t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t];
                for (i = 0; i < head_size; i++) xb[i] += a * v[i];
            }
        }

        linear(transformer, s->xb2, s->xb, T_WO, l, dim, dim);
        for (i = 0; i < dim; i++) x[i] += s->xb2[i];

        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);
        linear(transformer, s->hb, s->xb, T_W1, l, dim, hidden_dim);
        linear(transformer, s->hb2, s->xb, T_W3, l, dim, hidden_dim);

        /* SwiGLU */
        for (i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (float)(1.0 / (1.0 + safe_exp(-(double)val)));
            val *= s->hb2[i];
            s->hb[i] = val;
        }

        linear(transformer, s->xb, s->hb, T_W2, l, hidden_dim, dim);
        for (i = 0; i < dim; i++) x[i] += s->xb[i];
    }

    rmsnorm(x, x, w->rms_final_weight, dim);
    linear(transformer, s->logits, x, T_CLS, 0L, p->dim, p->vocab_size);
    return s->logits;
}

/* ------------------------------------------------------------------------ */
/* BPE tokenizer */

typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char **vocab;
    float *vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512];
} Tokenizer;

int compare_tokens(const void *a, const void *b)
{
    return strcmp(((TokenIndex *)a)->str, ((TokenIndex *)b)->str);
}

void build_tokenizer(Tokenizer *t, char *tokenizer_path, int vocab_size)
{
    FILE *file;
    int i, len;
    t->vocab_size = vocab_size;
    t->vocab = (char **)xcalloc(vocab_size, sizeof(char *));
    t->vocab_scores = (float *)xcalloc(vocab_size, sizeof(float));
    t->sorted_vocab = NULL;
    for (i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "couldn't load %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
    for (i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        if (fread(&len, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i] = (char *)xcalloc(len + 1, 1);
        if (len > 0 && fread(t->vocab[i], len, 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i][len] = '\0';
    }
    fclose(file);
    ieee_to_native(t->vocab_scores, vocab_size);
}

void free_tokenizer(Tokenizer *t)
{
    int i;
    for (i = 0; i < t->vocab_size; i++) free(t->vocab[i]);
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

char *decode(Tokenizer *t, int prev_token, int token)
{
    char *piece = t->vocab[token];
    unsigned int byte_val;
    if (prev_token == 1 && piece[0] == ' ') piece++;
    /* raw byte tokens look like '<0x01>' */
    if (piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && strlen(piece) == 6 && piece[5] == '>'
        && sscanf(piece + 3, "%2x", &byte_val) == 1) {
        piece = (char *)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

void safe_printf(char *piece)
{
    if (piece == NULL || piece[0] == '\0') return;
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) return;
    }
    printf("%s", piece);
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size)
{
    TokenIndex tok, *res;
    tok.str = str;
    tok.id = 0;
    res = (TokenIndex *)bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

void encode(Tokenizer *t, char *text, int bos, int eos, int *tokens, int *n_tokens)
{
    char *str_buffer, *c;
    size_t str_len = 0;
    int i, id;

    if (text == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }
    if (t->sorted_vocab == NULL) {
        t->sorted_vocab = (TokenIndex *)xcalloc(t->vocab_size, sizeof(TokenIndex));
        for (i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }
    str_buffer = (char *)xcalloc(t->max_token_length * 2 + 1 + 2, 1);
    *n_tokens = 0;
    if (bos) tokens[(*n_tokens)++] = 1;
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }
    /* UTF-8 aware first pass: look up each codepoint */
    for (c = text; *c != '\0'; c++) {
        if ((*c & 0xC0) != 0x80) str_len = 0;
        str_buffer[str_len++] = *c;
        str_buffer[str_len] = '\0';
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) continue;
        id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            for (i = 0; i < (int)str_len; i++) tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
        }
        str_len = 0;
    }
    /* greedily merge the best-scoring consecutive pair */
    for (;;) {
        float best_score = -1e10f;
        int best_id = -1, best_idx = -1;
        for (i = 0; i < (*n_tokens - 1); i++) {
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx == -1) break;
        tokens[best_idx] = best_id;
        for (i = best_idx + 1; i < (*n_tokens - 1); i++) tokens[i] = tokens[i + 1];
        (*n_tokens)--;
    }
    if (eos) tokens[(*n_tokens)++] = 2;
    free(str_buffer);
}

/* ------------------------------------------------------------------------ */
/* sampler */

typedef struct {
    float prob;
    int index;
} ProbIndex;

typedef struct {
    int vocab_size;
    ProbIndex *probindex;
    float temperature;
    float topp;
    unsigned long rng_state; /* 32-bit xorshift: VAX C has no 64-bit integers */
} Sampler;

static int debug = 0; /* -d 1: print each greedy choice and its margin over the runner-up */

int sample_argmax(float *probabilities, int n)
{
    int i, max_i = 0;
    float max_p = probabilities[0], second = -1e30f;
    for (i = 1; i < n; i++) {
        if (probabilities[i] > max_p) { second = max_p; max_i = i; max_p = probabilities[i]; }
        else if (probabilities[i] > second) second = probabilities[i];
    }
    if (debug) fprintf(stderr, "[%d %.4f %.4f]\n", max_i, max_p, max_p - second);
    return max_i;
}

int sample_mult(float *probabilities, int n, float coin)
{
    float cdf = 0.0f;
    int i;
    for (i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) return i;
    }
    return n - 1;
}

int compare_prob(const void *a, const void *b)
{
    const ProbIndex *a_ = (const ProbIndex *)a, *b_ = (const ProbIndex *)b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float *probabilities, int n, float topp, ProbIndex *probindex, float coin)
{
    int i, n0 = 0, last_idx;
    float cutoff = (1.0f - topp) / (n - 1);
    float cumulative_prob = 0.0f, r, cdf = 0.0f;
    for (i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare_prob);
    last_idx = n0 - 1;
    for (i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) { last_idx = i; break; }
    }
    r = coin * cumulative_prob;
    for (i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) return probindex[i].index;
    }
    return probindex[last_idx].index;
}

void build_sampler(Sampler *sampler, int vocab_size, float temperature, float topp, unsigned long seed)
{
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = seed ? seed : 1;
    sampler->probindex = (ProbIndex *)xcalloc(vocab_size, sizeof(ProbIndex));
}

void free_sampler(Sampler *sampler) { free(sampler->probindex); }

unsigned long random_u32(unsigned long *state)
{
    unsigned long x = *state;
    x ^= (x << 13) & 0xffffffffUL;
    x ^= x >> 17;
    x ^= (x << 5) & 0xffffffffUL;
    *state = x & 0xffffffffUL;
    return *state;
}

float random_f32(unsigned long *state)
{
    return (float)((random_u32(state) >> 8) / 16777216.0);
}

int sample(Sampler *sampler, float *logits)
{
    int q;
    float coin;
    if (sampler->temperature == 0.0f) return sample_argmax(logits, sampler->vocab_size);
    for (q = 0; q < sampler->vocab_size; q++) logits[q] /= sampler->temperature;
    softmax(logits, sampler->vocab_size);
    coin = random_f32(&sampler->rng_state);
    if (sampler->topp <= 0 || sampler->topp >= 1) return sample_mult(logits, sampler->vocab_size, coin);
    return sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
}

/* ------------------------------------------------------------------------ */
/* generation loop */

static double cpu_seconds(void) { return (double)clock() / CLOCKS_PER_SEC; }

void generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *prompt, int steps)
{
    int num_prompt_tokens = 0, next, token, pos = 0;
    int *prompt_tokens;
    double cpu0 = 0, cpu1;
    time_t wall0 = 0, wall1;
    char *piece;

    if (prompt == NULL) prompt = "";
    prompt_tokens = (int *)xcalloc((long)strlen(prompt) + 3, sizeof(int));
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) { fprintf(stderr, "expected at least 1 prompt token\n"); exit(EXIT_FAILURE); }

    token = prompt_tokens[0];
    while (pos < steps) {
        float *logits = forward(transformer, token, pos);
        if (pos < num_prompt_tokens - 1) next = prompt_tokens[pos + 1];
        else next = sample(sampler, logits);
        pos++;
        if (next == 1) break; /* BOS delimits sequences */
        piece = decode(tokenizer, token, next);
        safe_printf(piece);
        fflush(stdout);
        token = next;
        if (pos == 1) { cpu0 = cpu_seconds(); wall0 = time(NULL); } /* skip first-iteration warmup */
    }
    printf("\n");
    if (pos > 1) {
        cpu1 = cpu_seconds();
        wall1 = time(NULL);
        fprintf(stderr, "%d tokens; CPU %.2f s => %.3f tok/s; wall %ld s\n",
                pos - 1, cpu1 - cpu0, (pos - 1) / (cpu1 - cpu0 > 0 ? cpu1 - cpu0 : 0.01),
                (long)(wall1 - wall0));
    }
    free(prompt_tokens);
}

/* ------------------------------------------------------------------------ */
/* interactive story mode: the user and the model take turns writing one story */

#define STORY_SENTENCES 2   /* model stops after this many sentences per turn */
#define STORY_MAX_TURN 64   /* ...or this many tokens */
#define WRAP_COLUMN 72  /* words can arrive as several tokens: leave slack before column 80 */

static int out_col = 0;

/* print a token piece, wrapping at word boundaries */
static void wrap_print(char *piece)
{
    char *nl;
    size_t len;
    if (piece == NULL || piece[0] == '\0') return;
    if (piece[1] == '\0' && !(isprint((unsigned char)piece[0]) || isspace((unsigned char)piece[0]))) return;
    if ((nl = strrchr(piece, '\n')) != NULL) {
        printf("%s", piece);
        out_col = (int)strlen(nl + 1);
        return;
    }
    len = strlen(piece);
    if (piece[0] == ' ' && out_col == 0) { piece++; len--; }
    if (piece[0] == ' ' && out_col + (int)len > WRAP_COLUMN) {
        printf("\n");
        piece++;
        len--;
        out_col = 0;
    }
    printf("%s", piece);
    out_col += (int)len;
}

static int is_quit(char *line)
{
    char buf[8];
    int i;
    for (i = 0; line[i] != '\0' && i < 7; i++) buf[i] = (char)toupper((unsigned char)line[i]);
    buf[i] = '\0';
    return line[i] == '\0' && (strcmp(buf, "QUIT") == 0 || strcmp(buf, "EXIT") == 0);
}

void story(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, int ctx)
{
    char line[1024];
    int *toks;
    int ntok, pos = 0, token = 1, pending = 0, next, i, count, sentences;
    size_t len;
    double cpu0;
    char *piece;

    toks = (int *)xcalloc((long)sizeof(line) + 3, sizeof(int));
    printf("Interactive story: type a line and the VAX continues the story.\n");
    printf("Empty line = let the VAX carry on.  QUIT or Ctrl-Z = stop.\n");
    printf("Story memory: %d tokens.\n", ctx);
    for (;;) {
        printf("\n> ");
        fflush(stdout);
        if (fgets(line, sizeof(line), stdin) == NULL) break;
        len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (is_quit(line)) break;
        if (pos == 0 && !pending && len == 0) {
            strcpy(line, "Once upon a time");
            printf("%s\n", line);
        }
        /* a new story starts with BOS; later lines are appended */
        encode(tokenizer, line, pos == 0 && !pending, 0, toks, &ntok);
        if (pos + ntok + 2 >= ctx) {
            printf("[The story is as long as this VAX can remember. Starting a new one.]\n");
            pos = 0; pending = 0;
            continue;
        }
        cpu0 = cpu_seconds();
        /* feed the user's tokens; the last one stays pending for generation */
        for (i = 0; i < ntok; i++) {
            if (pending) forward(transformer, token, pos++);
            token = toks[i];
            pending = 1;
        }
        if (!pending) continue;
        out_col = 0;
        count = 0;
        sentences = 0;
        while (pos < ctx - 1) {
            float *logits = forward(transformer, token, pos++);
            next = sample(sampler, logits);
            if (next == 1 || next == 2) { /* model ended the story */
                printf("\n[The End]\n");
                pos = 0; pending = 0;
                break;
            }
            piece = decode(tokenizer, token, next);
            wrap_print(piece);
            fflush(stdout);
            token = next;
            count++;
            len = strlen(piece);
            if (len > 0 && (piece[len - 1] == '.' || piece[len - 1] == '!' || piece[len - 1] == '?'))
                sentences++;
            if (sentences >= STORY_SENTENCES || count >= STORY_MAX_TURN) break;
        }
        printf("\n");
        fprintf(stderr, "[%d tokens, %.1f CPU s; story %d/%d tokens]\n", count, cpu_seconds() - cpu0, pos, ctx);
        if (pos >= ctx - 1) {
            printf("[The story is as long as this VAX can remember. Starting a new one.]\n");
            pos = 0; pending = 0;
        }
    }
    printf("\n");
    free(toks);
}

void error_usage(void)
{
    fprintf(stderr, "Usage:   vaxrun <checkpoint> [options]\n");
    fprintf(stderr, "Example: vaxrun stories260K.bin -z tok512.bin -n 128 -i \"Once upon a time\"\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0 (0 = greedy)\n");
    fprintf(stderr, "  -p <float>  top-p (nucleus) sampling in [0,1], default 0.9\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -n <int>    number of steps to run, default 256. 0 = max_seq_len\n");
    fprintf(stderr, "  -i <string> input prompt\n");
    fprintf(stderr, "  -z <string> tokenizer path, default tokenizer.bin\n");
    fprintf(stderr, "  -d <int>    1 = print each greedy token id, logit and margin\n");
    fprintf(stderr, "  -m <mode>   generate (default) or story (interactive; -n = story memory)\n");
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[])
{
    char *checkpoint_path = NULL, *tokenizer_path = "tokenizer.bin", *prompt = NULL;
    float temperature = 1.0f, topp = 0.9f;
    int steps = 256, i, story_mode = 0;
    unsigned long rng_seed = 0;
    Transformer transformer;
    Tokenizer tokenizer;
    Sampler sampler;
    double t0;

    if (argc >= 2) checkpoint_path = argv[1]; else error_usage();
    for (i = 2; i < argc; i += 2) {
        if (i + 1 >= argc || argv[i][0] != '-' || strlen(argv[i]) != 2) error_usage();
        switch (tolower((unsigned char)argv[i][1])) {
        case 't': temperature = (float)atof(argv[i + 1]); break;
        case 'p': topp = (float)atof(argv[i + 1]); break;
        case 's': rng_seed = (unsigned long)atol(argv[i + 1]); break;
        case 'n': steps = atoi(argv[i + 1]); break;
        case 'i': prompt = argv[i + 1]; break;
        case 'z': tokenizer_path = argv[i + 1]; break;
        case 'm': story_mode = tolower((unsigned char)argv[i + 1][0]) == 's'; break;
        case 'd': debug = atoi(argv[i + 1]); break;
        default: error_usage();
        }
    }
    if (rng_seed == 0) rng_seed = (unsigned long)time(NULL);
    if (temperature < 0.0f) temperature = 0.0f;
    if (topp < 0.0f || 1.0f < topp) topp = 0.9f;
    if (steps < 0) steps = 0;

    t0 = cpu_seconds();
    build_transformer(&transformer, checkpoint_path);
    if (steps == 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len;
    malloc_run_state(&transformer.state, &transformer.config, steps, transformer.gs);
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);
    fprintf(stderr, "model: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d\n       %s",
            transformer.config.dim, transformer.config.hidden_dim, transformer.config.n_layers,
            transformer.config.n_heads, transformer.config.n_kv_heads, transformer.config.vocab_size,
            transformer.config.seq_len, transformer.quantized ? "int8" : "float32");
    if (transformer.quantized) fprintf(stderr, " gs=%d", transformer.gs);
    fprintf(stderr, "; file %ld bytes; memory %ld bytes; load %.2f CPU s\n",
            transformer.file_size, bytes_allocated, cpu_seconds() - t0);

    if (story_mode) story(&transformer, &tokenizer, &sampler, steps);
    else generate(&transformer, &tokenizer, &sampler, prompt, steps);

    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}
