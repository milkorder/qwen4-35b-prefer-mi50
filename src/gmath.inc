// gmath.inc - step 9b: glibc 2.41 (x86_64, FMA variant) expf ported to the card, so the card's exp matches the CPU reference bit for bit.
// Source: glibc-2.41 sysdeps/ieee754/flt-32/e_expf.c + e_exp2f_data.c (Szabolcs Nagy, ARM; LGPL-2.1+), built by glibc as __expf_fma
// (gcc -mfma contracts a*b+c into fma, including z*InvLn2N folded into kd and r; the r contraction was found needed by test). log1pf in glibc 2.41 is CORE-MATH (correctly rounded), so a correctly
// rounded log1pf matches it; the CORE-MATH code (revision bc385c2, MIT licence) is ported line by line below (checked exhaustively in exptest.hip).
__constant__ uint64_t GEXPF_T[32] = {
0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull, 0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull, 0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull, 0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull, 0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull };
__device__ __noinline__ float g_expf(float x) {
    const double InvLn2N = 0x1.71547652b82fep+0 * 32, SHIFT = 0x1.8p+52;
    const double C0 = 0x1.c6af84b912394p-5 / 32 / 32 / 32, C1 = 0x1.ebfce50fac4f3p-3 / 32 / 32, C2 = 0x1.62e42ff0c52d6p-1 / 32;
    uint32_t ux = __float_as_uint(x), abstop = (ux >> 20) & 0x7ff;
    if (abstop >= (__float_as_uint(88.0f) >> 20)) {
        if (ux == 0xff800000u) return 0.0f;
        if (abstop >= (0x7f800000u >> 20)) return x + x;
        if (x > 0x1.62e42ep6f) return __uint_as_float(0x7f800000u);   // overflow: 0x1p97f * 0x1p97f
        if (x < -0x1.9fe368p6f) return 0.0f;                            // underflow: 0x1p-95f * 0x1p-95f
        if (x < -0x1.9d1d9ep6f) return 0x1p-149f;                       // may-underflow: 0x1.4p-75f squared rounds to the smallest subnormal
    }
    double xd = (double)x, kd = fma(InvLn2N, xd, SHIFT); uint64_t ki = (uint64_t)__double_as_longlong(kd); kd -= SHIFT; double r = fma(InvLn2N, xd, -kd);
    uint64_t t = GEXPF_T[ki % 32]; t += ki << (52 - 5); double s = __longlong_as_double((long long)t);
    double zz = fma(C0, r, C1), r2 = r * r, y = fma(C2, r, 1.0); y = fma(zz, r2, y); y = y * s; return (float)y;
}
__constant__ double GL1_X0[32] = { 0x1.f81f82p-1, 0x1.e9131acp-1, 0x1.dae6077p-1, 0x1.cd85689p-1, 0x1.c0e0704p-1, 0x1.b4e81b5p-1, 0x1.a98ef6p-1, 0x1.9ec8e95p-1, 0x1.948b0fdp-1, 0x1.8acb90fp-1, 0x1.8181818p-1, 0x1.78a4c81p-1,
  0x1.702e05cp-1, 0x1.6816817p-1, 0x1.605816p-1, 0x1.58ed231p-1, 0x1.51d07ebp-1, 0x1.4afd6ap-1, 0x1.446f865p-1, 0x1.3e22cbdp-1, 0x1.3813814p-1, 0x1.323e34ap-1, 0x1.2c9fb4ep-1, 0x1.27350b9p-1,
  0x1.21fb781p-1, 0x1.1cf06aep-1, 0x1.1811812p-1, 0x1.135c811p-1, 0x1.0ecf56cp-1, 0x1.0a6810ap-1, 0x1.0624dd3p-1, 0x1.0204081p-1 };
__constant__ double GL1_LIXB[32] = { 0x1.fc0a8909b4218p-7, 0x1.77458f51aac89p-5, 0x1.341d793afb997p-4, 0x1.a926d3a5ebd2ap-4, 0x1.0d77e7a8a823dp-3, 0x1.44d2b6c557102p-3, 0x1.7ab89040accecp-3, 0x1.af3c94ecab3d6p-3, 0x1.e27076d54e6c9p-3,
  0x1.0a324e3888ad5p-2, 0x1.22941fc0c7357p-2, 0x1.3a64c56ae3fdbp-2, 0x1.51aad874af21fp-2, 0x1.686c81d300eap-2, 0x1.7eaf83c7fa9b5p-2, 0x1.947941aa610ecp-2, 0x1.a9cec9a3f023bp-2, 0x1.beb4d9ea4156ep-2,
  0x1.d32fe7f35e5c7p-2, 0x1.e7442617b817ap-2, 0x1.faf588dd5ed1p-2, 0x1.0723e5c635c39p-1, 0x1.109f39d53c99p-1, 0x1.19ee6b38a4668p-1, 0x1.23130d7f93c3bp-1, 0x1.2c0e9ec9b0b85p-1, 0x1.34e289cb35eccp-1,
  0x1.3d9026ad3d3f3p-1, 0x1.4618bc1eadbbbp-1, 0x1.4e7d8127dd8a9p-1, 0x1.56bf9d5967092p-1, 0x1.5ee02a926936ep-1 };
__constant__ double GL1_LIX[32] = { 0x1.fc0a890fc03e4p-7, 0x1.77458f532dcfcp-5, 0x1.341d793bbd1d1p-4, 0x1.a926d3a6ad563p-4, 0x1.0d77e7a908e59p-3, 0x1.44d2b6c5b7d1ep-3, 0x1.7ab890410d909p-3, 0x1.af3c94ed0bff3p-3, 0x1.e27076d5af2e6p-3,
  0x1.0a324e38b90e3p-2, 0x1.22941fc0f7966p-2, 0x1.3a64c56b145eap-2, 0x1.51aad874df82dp-2, 0x1.686c81d3314afp-2, 0x1.7eaf83c82afc3p-2, 0x1.947941aa916fbp-2, 0x1.a9cec9a42084ap-2, 0x1.beb4d9ea71b7cp-2,
  0x1.d32fe7f38ebd5p-2, 0x1.e7442617e8788p-2, 0x1.faf588dd8f31fp-2, 0x1.0723e5c64df4p-1, 0x1.109f39d554c97p-1, 0x1.19ee6b38bc96fp-1, 0x1.23130d7fabf43p-1, 0x1.2c0e9ec9c8e8cp-1, 0x1.34e289cb4e1d3p-1,
  0x1.3d9026ad556fbp-1, 0x1.4618bc1ec5ec2p-1, 0x1.4e7d8127f5bb1p-1, 0x1.56bf9d597f399p-1, 0x1.5ee02a9281675p-1 };
__constant__ double GL1_B[8] = { 0x1p+0, -0x1p-1, 0x1.5555555556f6bp-2, -0x1.00000000029b9p-2, 0x1.9999988d176e4p-3, -0x1.55555418889a7p-3, 0x1.24adeca50e2bcp-3, -0x1.001ba33bf57cfp-3 };
__device__ __noinline__ float g_log1pf(float x) {   // inputs used here: x > -1, finite (softplus); special cases (x <= -1, inf, nan) as glibc
    const double *b = GL1_B; double z = x; uint32_t ux = __float_as_uint(x), ax = ux & 0x7fffffffu;
    if (ax < 0x3c880000u) {
        if (ax < 0x33000000u) { if (!ax) return x; return fmaf(x, -x, x); }
        double z2 = z * z, z4 = z2 * z2; double f = z2 * ((b[1] + z * b[2]) + z2 * (b[3] + z * b[4]) + z4 * ((b[5] + z * b[6]) + z2 * b[7]));
        double r = z + f; if (((uint64_t)__double_as_longlong(r) & 0xfffffffull) == 0) r += 0x1p14 * (f + (z - r)); return (float)r;
    }
    if (ux >= 0xbf800000u || ax >= 0x7f800000u) { if (ux == 0xbf800000u) return -__uint_as_float(0x7f800000u); if (ux == 0x7f800000u) return x; if ((ux << 1) > 0xff000000u) return x + x; return __uint_as_float(0x7fc00000u); }
    uint64_t tp = (uint64_t)__double_as_longlong(z + 1); int e = (int)(tp >> 52); uint64_t m52 = tp & (~0ull >> 12); unsigned j = (unsigned)((tp >> (52 - 5)) & 31); e -= 0x3ff;
    double xd = __longlong_as_double((long long)(m52 | (0x3ffull << 52))); z = xd * GL1_X0[j] - 1;
    const double c1 = 0x1.ffffffe1cbed5p-1, c2 = -0x1.ffffff7d1b014p-2, c3 = 0x1.5564e0ed3613ap-2, c4 = -0x1.0012232a00d4ap-2, ln2 = 0x1.62e42fefa39efp-1;
    double z2 = z * z, r = (ln2 * e + GL1_LIXB[j]) + z * ((c1 + z * c2) + z2 * (c3 + z * c4));
    float ub = (float)r, lb = (float)(r + 2.2e-11);
    if (ub != lb) {
        double z4 = z2 * z2, f = z * ((b[0] + z * b[1]) + z2 * (b[2] + z * b[3]) + z4 * ((b[4] + z * b[5]) + z2 * (b[6] + z * b[7])));
        const double ln2l = 0x1.7f7d1cf79abcap-20, ln2h = 0x1.62e4p-1; double Lh = ln2h * e, Ll = ln2l * e, rl = f + Ll + GL1_LIX[j], tr = rl + Lh;
        if (((uint64_t)__double_as_longlong(tr) & 0xfffffffull) == 0) {
            if (x == -0x1.247ab0p-6f) return -0x1.271f0ep-6f - 0x1p-31f; if (x == -0x1.3a415ep-5f) return -0x1.407112p-5f + 0x1p-30f; if (x == 0x1.fb035ap-2f) return 0x1.9bddc2p-2f + 0x1p-27f;
            tr += 64 * (rl + (Lh - tr));
        } else if (rl + (Lh - tr) == 0.0) {
            if (x == 0x1.b7fd86p-4f) return 0x1.a1ece2p-4f + 0x1p-29f; if (x == -0x1.3a415ep-5f) return -0x1.407112p-5f + 0x1p-30f; if (x == 0x1.43c7e2p-6f) return 0x1.409f80p-6f + 0x1p-31f;
        }
        ub = (float)tr;
    }
    return ub;
}
