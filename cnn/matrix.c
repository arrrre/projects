#include <math.h>
#include <stdio.h>
#include <string.h>

#include "matrix.h"
#include "prng.h"

matrix* mat_create(mem_arena* arena, u32 rows, u32 cols) {
    matrix* mat = PUSH_STRUCT(arena, matrix);

    mat->rows = rows;
    mat->cols = cols;
    mat->data = PUSH_ARRAY(arena, f32, (u64)rows * cols);

    return mat;
}

matrix* mat_load(mem_arena* arena, u32 rows, u32 cols, const char* filename) {
    matrix* mat = mat_create(arena, rows, cols);

    FILE* f = fopen(filename, "rb");

    fseek(f, 0, SEEK_END);
    u64 size = ftell(f);
    fseek(f, 0, SEEK_SET);

    size = MIN(size, sizeof(f32) * rows * cols);

    fread(mat->data, 1, size, f);

    fclose(f);

    return mat;
}

b32 mat_copy(matrix* dst, matrix* src) {
    if (dst->rows != src->rows || dst->cols != src->cols) { return false; }

    memcpy(dst->data, src->data, sizeof(f32) * (u64)dst->rows * dst->cols);

    return true;
}

void mat_print(matrix* mat) {
    for (u64 i = 0; i < mat->rows; i++) {
        for (u64 j = 0; j < mat->cols; j++) {
            printf("% .2f ", mat->data[j + i * mat->cols]);
        }

        printf("\n");
    }
}

void mat_clear(matrix* mat) {
    memset(mat->data, 0, sizeof(f32) * (u64)mat->rows * mat->cols);
}

void mat_fill(matrix* mat, f32 x) {
    u64 size = (u64)mat->rows * mat->cols;

    for (u64 i = 0; i < size; i++) {
        mat->data[i] = x;
    }
}

void mat_fill_rand(matrix* mat, f32 lower, f32 upper) {
    u64 size = (u64)mat->rows * mat->cols;

    for (u64 i = 0; i < size; i++) {
        mat->data[i] = prng_randf() * (upper - lower) + lower;
    }
}

void mat_scale(matrix* mat, f32 scale) {
    u64 size = (u64)mat->rows * mat->cols;

    for (u64 i = 0; i < size; i++) {
        mat->data[i] *= scale;
    }
}

f32 mat_sum(matrix* mat) {
    u64 size = (u64)mat->rows * mat->cols;

    f32 sum = 0.0f;
    for (u64 i = 0; i < size; i++) {
        sum += mat->data[i];
    }

    return sum;
}

b32 mat_sum_rows(matrix* out, matrix* in, b8 zero_out) {
    if (out->rows != in->rows || out->cols != 1) { return false; }

    if (zero_out) { mat_clear(out); }

    for (u32 i = 0; i < out->rows; i++) {
        for (u32 j = 0; j < in->cols; j++) {
            out->data[i] += in->data[j + i * in->cols];
        }
    }

    return true;
}

b32 mat_sum_cols(matrix* out, matrix* in, b8 zero_out) {
    if (out->cols != in->cols || out->rows != 1) { return false; }

    if (zero_out) { mat_clear(out); }

    for (u32 j = 0; j < in->rows; j++) {
        for (u32 i = 0; i < out->cols; i++) {
            out->data[i] += in->data[i + j * in->cols];
        }
    }

    return true;
}

u64 mat_argmax(matrix* mat) {
    u64 size = (u64)mat->rows * mat->cols;

    u64 max_i = 0;
    for (u64 i = 0; i < size; i++) {
        if (mat->data[i] > mat->data[max_i]) {
            max_i = i;
        }
    }

    return max_i;
}

u64 mat_argmax_row(matrix* mat, u32 r) {
    u64 max_i = 0;
    for (u64 i = 0; i < mat->cols; i++) {
        if (mat->data[i + r * mat->cols] > mat->data[max_i + r * mat->cols]) {
            max_i = i;
        }
    }

    return max_i;
}

u64 mat_argmax_col(matrix* mat, u32 c) {
    u64 max_i = 0;
    for (u64 i = 0; i < mat->rows; i++) {
        if (mat->data[c + i * mat->cols] > mat->data[c + max_i * mat->cols]) {
            max_i = i;
        }
    }

    return max_i;
}

b32 mat_add(matrix* out, const matrix* a, const matrix* b) {
    if (a->rows != b->rows || a->cols != b->cols) { return false; }
    if (out->rows != a->rows || out->cols != a->cols) { return false; }

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }

    return true;
}

b32 mat_sub(matrix* out, const matrix* a, const matrix* b) {
    if (a->rows != b->rows || a->cols != b->cols) { return false; }
    if (out->rows != a->rows || out->cols != a->cols) { return false; }

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; i++) {
        out->data[i] = a->data[i] - b->data[i];
    }

    return true;
}

void _mat_mul_nn(matrix* out, const matrix* a, const matrix* b) {
    for (u64 i = 0; i < out->rows; i++) {
        for (u64 k = 0; k < a->cols; k++) {
            for (u64 j = 0; j < out->cols; j++) {
                out->data[j + i * out->cols] += 
                    a->data[k + i * a->cols] * 
                    b->data[j + k * b->cols];
            }
        }
    }
}

void _mat_mul_nt(matrix* out, const matrix* a, const matrix* b) {
    for (u64 i = 0; i < out->rows; i++) {
        for (u64 j = 0; j < out->cols; j++) {
            for (u64 k = 0; k < a->cols; k++) {
                out->data[j + i * out->cols] += 
                    a->data[k + i * a->cols] * 
                    b->data[k + j * b->cols];
            }
        }
    }
}

void _mat_mul_tn(matrix* out, const matrix* a, const matrix* b) {
    for (u64 k = 0; k < a->rows; k++) {
        for (u64 i = 0; i < out->rows; i++) {
            for (u64 j = 0; j < out->cols; j++) {
                out->data[j + i * out->cols] += 
                    a->data[i + k * a->cols] * 
                    b->data[j + k * b->cols];
            }
        }
    }
}

void _mat_mul_tt(matrix* out, const matrix* a, const matrix* b) {
    for (u64 i = 0; i < out->rows; i++) {
        for (u64 j = 0; j < out->cols; j++) {
            for (u64 k = 0; k < a->rows; k++) {
                out->data[j + i * out->cols] += 
                    a->data[i + k * a->cols] * 
                    b->data[k + j * b->cols];
            }
        }
    }
}

b32 mat_mul(
    matrix* out, const matrix* a, const matrix* b,
    b8 zero_out, b8 transpose_a, b8 transpose_b
) {
    u32 a_rows = transpose_a ? a->cols : a->rows;
    u32 a_cols = transpose_a ? a->rows : a->cols;
    u32 b_rows = transpose_b ? b->cols : b->rows;
    u32 b_cols = transpose_b ? b->rows : b->cols;

    if (a_cols != b_rows) { return false; }
    if (out->rows != a_rows || out->cols != b_cols) { return false; }

    if (zero_out) { mat_clear(out); }

    u32 transpose = (transpose_a << 1) | transpose_b;
    switch (transpose) {
        case 0b00: { _mat_mul_nn(out, a, b); } break;
        case 0b01: { _mat_mul_nt(out, a, b); } break;
        case 0b10: { _mat_mul_tn(out, a, b); } break;
        case 0b11: { _mat_mul_tt(out, a, b); } break;
    }

    return true;
}

b32 mat_mul_ew(matrix* out, const matrix* a, const matrix* b) {
    if (a->rows != b->rows || a->cols != b->cols) { return false; }
    if (out->rows != a->rows || out->cols != a->cols) { return false; }

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; i++) {
        out->data[i] = a->data[i] * b->data[i];
    }

    return true;
}

void _mat_conv_same(matrix* out, const matrix* a, const matrix* b) {
    for (u64 i = 0; i < out->rows; i++) {
        for (u64 j = 0; j < out->cols; j++) {
            for (u64 k = 0; k < b->rows; k++) {
                for (u64 l = 0; l < b->cols; l++) {
                    i64 r = i - b->rows / 2 + k;
                    i64 c = j - b->cols / 2 + l;

                    if (r < 0 || r >= a->rows) { continue; }
                    if (c < 0 || c >= a->cols) { continue; }

                    out->data[j + i * out->cols] +=
                        a->data[c + r * a->cols] *
                        b->data[l + k * b->cols];
                }
            }
        }
    }
}

void _mat_conv_valid(matrix* out, const matrix* a, const matrix* b) {
    for (u64 i = 0; i < out->rows; i++) {
        for (u64 j = 0; j < out->cols; j++) {
            for (u64 k = 0; k < b->rows; k++) {
                for (u64 l = 0; l < b->cols; l++) {
                    i64 r = i + k;
                    i64 c = j + l;

                    if (r < 0 || r >= a->rows) { continue; }
                    if (c < 0 || c >= a->cols) { continue; }

                    out->data[j + i * out->cols] +=
                        a->data[c + r * a->cols] *
                        b->data[l + k * b->cols];
                }
            }
        }
    }
}

b32 mat_conv(
    matrix* out, const matrix* a, const matrix* b, b8 zero_out, conv_mode mode
) {
    u32 out_rows = mode == MODE_SAME ? a->rows : a->rows - b->rows + 1;
    u32 out_cols = mode == MODE_SAME ? a->cols : a->cols - b->cols + 1;

    if (out->rows != out_rows || out->cols != out_cols) { return false; }
    if ((f64)b->rows / 2 == 0 || (f64)b->cols / 2 == 0) { return false; }

    if (zero_out) { mat_clear(out); }

    switch (mode) {
        case MODE_SAME: { _mat_conv_same(out, a, b); } break;
        case MODE_VALID: { _mat_conv_valid(out, a, b); } break;
    }

    return true;
}

b32 mat_relu(matrix* out, const matrix* in) {
    if (out->rows != in->rows || out->cols != in->cols) { return false; }

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; i++) {
        out->data[i] = MAX(0, in->data[i]);
    }

    return true;
}

b32 mat_softmax(matrix* out, const matrix* in) {
    if (out->rows != in->rows || out->cols != in->cols) { return false; }
    
    for (u32 r = 0; r < in->rows; r++) {
        f32 max_val = in->data[r * in->cols];
        for (u32 c = 1; c < in->cols; c++) {
            max_val = MAX(max_val, in->data[c + r * in->cols]);
        }

        f32 sum = 0.0f;
        for (u32 c = 0; c < in->cols; c++) {
            f32 x = expf(in->data[c + r * in->cols] - max_val);
            out->data[c + r * in->cols] = x;
            sum += x;
        }

        for (u32 c = 0; c < in->cols; c++) {
            out->data[c + r * in->cols] /= (sum + 1e-8f);
        }
    }

    return true;
}

f32 mat_cross_entropy(const matrix* p, const matrix* q) {
    if (p->rows != q->rows || p->cols != q->cols) { return false; }
    
    u64 size = (u64)p->rows * p->cols;

    f32 total_loss = 0.0f;
    for (u32 i = 0; i < size; i++) {
        total_loss -= p->data[i] > 0.0f ?
            p->data[i] * logf(q->data[i] + 1e-8f) : 0.0f;
    }

    return total_loss / p->rows;
}

b32 mat_relu_add_grad(matrix* out, const matrix* in, const matrix* grad) {
    if (out->rows != in->rows || out->cols != in->cols) { return false; }
    if (out->rows != grad->rows || out->cols != grad->cols) { return false; }

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; i++) {
        out->data[i] += in->data[i] > 0.0f ? grad->data[i] : 0.0f;
    }

    return true;
}
