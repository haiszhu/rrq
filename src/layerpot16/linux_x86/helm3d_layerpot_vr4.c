/* The Helmholtz kernels of order 4. Each one declines for now, and the plain code of helm3d_layerpot.f90 and helm3d_close.f90 runs,
 * as fast as plain C. Placeholder: AVX2 to be written and timed on Linux x86-64, as apple_arm64/helm3d_layerpot_vr4.c does it
 * in NEON. */
#define DECLINE(name) int name(void) { return 1; }
DECLINE(lp4_helm3ds)
DECLINE(lp4_helm3dd)
DECLINE(lp4_helm3dsn)
DECLINE(lp4_helm3ddn)
DECLINE(lp4_helm3dslp_split_apply)
DECLINE(lp4_helm3ddlp_split_apply)
DECLINE(lp4_helm3dslpn_split_apply)
DECLINE(lp4_helm3ddlpn_split_apply)
DECLINE(lp4_helm3dslp_split)
DECLINE(lp4_helm3ddlp_split)
DECLINE(lp4_helm3dslpn_split)
DECLINE(lp4_helm3ddlpn_split)
DECLINE(lp4_helm3dslp_paired_matrix)
DECLINE(lp4_helm3ddlp_paired_matrix)
DECLINE(lp4_helm3dslpn_paired_matrix)
DECLINE(lp4_helm3ddlpn_paired_matrix)
