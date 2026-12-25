# Whole-mesh Fortran library. Run make cpu or make mpi from src.
# Link with -fopenmp and BLAS/LAPACK. Modules and the archive are under build/rrq/<target>.
BUILD_MK := $(abspath $(lastword $(MAKEFILE_LIST)))
ROOT := $(abspath $(dir $(BUILD_MK))/..)
OUT := $(ROOT)/build/rrq
MPIFC ?= mpifort
export OMPI_FC = $(FC)
.DEFAULT_GOAL := cpu
SYSTEM := $(shell uname -s)
ifeq ($(SYSTEM),Darwin)
PLATFORM := apple_arm64
FC = gfortran-16
CC = clang
OPENBLAS ?= /opt/homebrew/opt/openblas
BLAS_LIBS ?= -L$(OPENBLAS)/lib -lopenblas
ARCH_FLAGS := -mcpu=apple-m1
ORDER4 := src/rrq4_mod.f90
DEFS := -DRRQ_ORDER4
else
PLATFORM := linux_x86
FC = gfortran
CC = gcc
BLAS_LIBS ?= -lopenblas
ARCH_FLAGS := -mavx2 -mfma
endif
FFLAGS := -O3 -ffp-contract=off -fno-unsafe-math-optimizations -cpp -frecursive -ffree-line-length-none -fPIC
CFLAGS := -O3 -ffp-contract=off -fno-fast-math -fPIC

QA_SRC := external/QuatApproximation/src
QA := $(QA_SRC)/quatapprox16
LQ := external/LineQuaaadrature/src
LP := src/layerpot16
PG := src/patchgeom16
RF := $(LQ)/rootfinder16
SSQ := $(LQ)/ssqmoments16
LINE := $(LQ)/linepot16
SA := $(LQ)/solidangle16

# The original RRQ modules use 64-bit default integers. Only QuatApproximation
# supplies the koorn_geom_mod with koorn_pols_batch_r64.
REF_SRC := $(addprefix $(QA_SRC)/,quatapproximation_mod.f90 harmonic_mod.f90 koorn_geom_mod.f90 \
    qkernel_mod.f90 omega_mod.f90 tensor_geom_mod.f90) \
    $(addprefix $(LQ)/,linequaaadrature_mod.f90 adaptive_mod.f90 kernel_mod.f90 solidangle_mod.f90 \
    lap3d_mod.f90 lap3d_simd_mod.f90) src/patch_refine_mod.f90 src/lap3d_close_mod.f90
REF_DATA := $(QA_SRC)/koorn-uvs-dat.txt $(QA_SRC)/koorn-wts-dat.txt
REF_DIR := $(OUT)/reference
REF_LIB := $(REF_DIR)/libreference.a

# Each component exports its own order-specific modules before its generic interface.
orders = $(addprefix $(1)/orders/,vr16.f90 vr8.f90 vr4.f90)
FORTRAN := $(call orders,$(PG)) $(PG)/patchgeom.f90 \
    $(QA)/$(PLATFORM)/interfaces.f90 $(call orders,$(QA)) $(QA)/quatapprox.f90 \
    $(call orders,$(RF)) $(RF)/rootfinder.f90 \
    $(call orders,$(SSQ)) $(addprefix $(SSQ)/,single_root_moments.f90 dual_root_moments.f90 gl_transform.f90) \
    $(call orders,$(LINE)) $(LINE)/line3_weights.f90 $(LINE)/lap3d_edge_weights.f90 \
    $(call orders,$(SA)) $(SA)/asvestas_solid_angle.f90 \
    $(LP)/vr_reference.f90 $(call orders,$(LP)) $(LP)/lp_regions.f90 \
    $(addprefix $(LP)/,lap3d_layerpot.f90 lap3d_close.f90 sto3d_close.f90 helm3d_layerpot.f90 helm3d_close.f90 sto3d_layerpot.f90) \
    src/rrq16_mod.f90 src/rrq8_mod.f90 $(ORDER4)
CORE_LIB := $(OUT)/libpatch.a
F_OBJ := $(foreach f,$(FORTRAN),$(OUT)/$(subst /,_,$(f)).o)
DIRS := $(addsuffix /$(PLATFORM),$(PG) $(QA) $(RF) $(SSQ) $(LINE) $(SA) $(LP))
NATIVE := $(LQ)/lap3d_simd.c $(patsubst $(ROOT)/%,%,$(foreach d,$(DIRS),$(wildcard $(ROOT)/$(d)/*.c $(ROOT)/$(d)/*.S)))
OBJ := $(addprefix $(OUT)/,$(addsuffix .o,$(NATIVE)))
CPU_SRC := src/rrq_device.f90 src/rrq_cpu.f90
MESH_FLAGS := $(DEFS) -fopenmp
.DELETE_ON_ERROR:
# One native GPU backend per platform. Only orders 16 and 8 run on a GPU.
ifeq ($(PLATFORM),apple_arm64)
GPU := metal
GPU_CPP := -DRRQ_METAL
GPU_SRC := $(addprefix src/apple_metal/,rrq16_metal.f90 rrq16_sources.f90 rrq8_metal.f90 rrq8_tables.f90 rrq_metal.f90)
METAL := src/apple_metal/rrq16_metal src/apple_metal/rrq8_metal $(LP)/apple_metal/lap3d_mid_vr16 \
    $(LQ)/linepot16/apple_metal/linepot16_metal $(LQ)/rootfinder16/apple_metal/rf16_metal \
    $(LQ)/solidangle16/apple_metal/sa16_metal $(LQ)/ssqmoments16/apple_metal/ssq16_metal
GPU_OBJ := $(addprefix $(OUT)/gpu/,$(addsuffix .m.o,$(METAL) $(QA)/apple_metal/launch) \
    $(addsuffix .embed.o,$(METAL) $(QA)/apple_metal/sources))
GPU_LIBS := -framework Metal -framework Foundation
$(OUT)/gpu/%.m.o: $(ROOT)/%.m $(BUILD_MK)
	@mkdir -p "$(@D)"
	@$(CC) -O2 -fobjc-arc -MMD -MP -c "$<" -o "$@"

$(OUT)/gpu/%.embed.o: $(ROOT)/%.S $(wildcard $(addsuffix *.metal,$(dir $(addprefix $(ROOT)/,$(METAL) $(PG)/apple_metal/vr8 $(QA)/apple_metal/sources)))) $(BUILD_MK)
	@mkdir -p "$(@D)"
	@$(CC) -I"$(<D)" -c "$<" -o "$@"

-include $(patsubst %.o,%.d,$(filter %.m.o,$(GPU_OBJ)))

else
GPU := cuda
GPU_CPP := -DRRQ_CUDA
GPU_SRC := $(addprefix src/linux_cuda/,rrq16_cuda.f90 rrq8_cuda.f90 rrq_cuda.f90)
CUDA_ARCH ?= sm_89
NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17
GPU_LIBS ?= -lstdc++ -lcudart
CUDA_DIRS := $(addsuffix /linux_cuda,src $(LP) $(QA) $(RF) $(LINE) $(SSQ) $(SA))
CUDA_SRC := $(patsubst $(ROOT)/%,%,$(foreach d,$(CUDA_DIRS),$(wildcard $(ROOT)/$(d)/*.cu $(ROOT)/$(d)/*.cpp)))
CLOSE8 := $(addprefix $(OUT)/gpu/rrq8_close_,1.o 2.o 3.o)
GPU_OBJ := $(addprefix $(OUT)/gpu/,$(addsuffix .o,$(filter-out src/linux_cuda/rrq8_close.cu,$(CUDA_SRC)))) $(CLOSE8)
CUDA_COMPILE = $(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -Xcompiler=-fPIC -MMD -MP
$(OUT)/gpu/src/linux_cuda/rrq16_%.cu.o $(OUT)/gpu/$(LP)/linux_cuda/%.cu.o \
$(OUT)/gpu/$(SSQ)/linux_cuda/%.cu.o $(OUT)/gpu/$(RF)/linux_cuda/%.cu.o: NVCCFLAGS += --fmad=false
$(OUT)/gpu/$(QA)/linux_cuda/setup_vr16.cu.o: NVCCFLAGS += --fmad=false

$(OUT)/gpu/%.cu.o: $(ROOT)/%.cu $(BUILD_MK)
	@mkdir -p "$(@D)"
	$(CUDA_COMPILE) -c "$<" -o "$@"

$(OUT)/gpu/%.cpp.o: $(ROOT)/%.cpp $(BUILD_MK)
	@mkdir -p "$(@D)"
	$(CUDA_COMPILE) -Xcompiler=-ffp-contract=off -c "$<" -o "$@"

# Compile the order-8 close kernels once per equation family.
$(CLOSE8): $(OUT)/gpu/rrq8_close_%.o: $(ROOT)/src/linux_cuda/rrq8_close.cu $(BUILD_MK)
	@mkdir -p "$(@D)"
	$(CUDA_COMPILE) -DRRQ8_FAMILY=$* -c "$<" -o "$@"

-include $(GPU_OBJ:.o=.d)
endif

.PHONY: cpu mpi $(GPU)
cpu: $(OUT)/cpu/librrq.a
mpi: $(OUT)/mpi/librrq.a
$(GPU): $(OUT)/$(GPU)/librrq.a

# The MPI library runs on CPUs. The Metal and CUDA libraries also support single-process CPU plans.
$(OUT)/mpi/librrq.a: MESH_FC = $(MPIFC)
$(OUT)/mpi/librrq.a: MESH_CPP = -DRRQ_MPI
$(OUT)/cpu/librrq.a $(OUT)/$(GPU)/librrq.a: MESH_FC = $(FC)
$(OUT)/$(GPU)/librrq.a: MESH_CPP = $(GPU_CPP)
$(OUT)/$(GPU)/librrq.a: BACKEND = $(GPU_SRC)
$(OUT)/$(GPU)/librrq.a: $(addprefix $(ROOT)/,$(GPU_SRC)) $(GPU_OBJ)
$(OUT)/cpu/librrq.a $(OUT)/mpi/librrq.a $(OUT)/$(GPU)/librrq.a: $(addprefix $(ROOT)/,$(CPU_SRC) src/rrq.f90) $(CORE_LIB) $(OBJ)
	@mkdir -p $(@D)
	cd "$(@D)" && $(MESH_FC) $(FFLAGS) $(MESH_FLAGS) $(MESH_CPP) -I$(OUT) -I$(REF_DIR) \
	    -c $(addprefix $(ROOT)/,$(CPU_SRC) $(BACKEND) src/rrq.f90)
	@$(AR) rcs "$@.tmp" $(addprefix $(@D)/,$(notdir $(CPU_SRC:.f90=.o) $(BACKEND:.f90=.o))) $(@D)/rrq.o \
	    $(F_OBJ) $(addprefix $(REF_DIR)/,$(notdir $(REF_SRC:.f90=.o))) $(filter %.o,$^)
	@mv "$@.tmp" "$@"

$(REF_LIB): $(addprefix $(ROOT)/,$(REF_SRC) $(REF_DATA)) $(BUILD_MK)
	@mkdir -p $(@D)
	@cd "$(@D)" && $(FC) $(FFLAGS) -fdefault-integer-8 -DBIESOLVER_R64_ONLY \
	    -I$(ROOT)/$(QA_SRC) -c $(addprefix $(ROOT)/,$(REF_SRC))
	@cd "$(@D)" && $(AR) rcs "$@" $(notdir $(REF_SRC:.f90=.o))

# Unique object names keep the seven copies of orders/vr*.f90 distinct.
$(CORE_LIB): $(addprefix $(ROOT)/,$(FORTRAN)) $(REF_LIB) $(BUILD_MK)
	@echo "Building patch kernels for $(PLATFORM)"
	@set -e; cd "$(OUT)"; for f in $(FORTRAN); do \
	    flags=; case "$$f" in */line3_weights.f90) flags=-fstack-arrays;; esac; \
	    $(FC) $(FFLAGS) $(DEFS) $$flags -I$(REF_DIR) -c "$(ROOT)/$$f" -o "$$(echo $$f | tr / _).o"; \
	done
	@$(AR) rcs "$@.tmp" $(F_OBJ)
	@mv "$@.tmp" "$@"

ifeq ($(PLATFORM),apple_arm64)
$(OUT)/$(LP)/apple_arm64/%.c.o: ARCH_FLAGS := -mcpu=native
endif
$(filter %8.c.o,$(OBJ)): CFLAGS += -ffp-contract=fast -fno-math-errno
$(OUT)/$(LINE)/$(PLATFORM)/line_nodal.c.o: CFLAGS += -fno-math-errno

$(OUT)/%.c.o: $(ROOT)/%.c $(BUILD_MK)
	@mkdir -p $(@D)
	@$(CC) $(CFLAGS) $(ARCH_FLAGS) -MMD -MP -c $< -o $@

$(OUT)/%.S.o: $(ROOT)/%.S $(BUILD_MK)
	@mkdir -p $(@D)
	@$(CC) -O3 -c $< -o $@

-include $(OBJ:.o=.d)
