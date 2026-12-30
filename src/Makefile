# Unified Fortran library. Run make cpu, mpi, metal, mpi-metal or cuda from src.
# Use make python for the CPU bridge and make generate to refresh the checked-in kernels.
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
else
PLATFORM := linux_x86
FC = gfortran
CC = gcc
BLAS_LIBS ?= -lopenblas
ARCH_FLAGS := -mavx2 -mfma
endif
DEFS := -DRRQ_ORDER4
FFLAGS := $(if $(filter linux_x86,$(PLATFORM)),$(ARCH_FLAGS)) -O3 -ffp-contract=off -fno-unsafe-math-optimizations -cpp -frecursive -ffree-line-length-none -fPIC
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
FORTRAN := $(PG)/orders/tables.f90 $(call orders,$(PG)) $(PG)/patchgeom.f90 \
    $(call orders,$(RF)) $(RF)/rootfinder.f90 \
    $(call orders,$(SSQ)) $(addprefix $(SSQ)/,single_root_moments.f90 dual_root_moments.f90 gl_transform.f90) \
    $(call orders,$(LINE)) $(LINE)/line3_weights.f90 $(LINE)/lap3d_edge_weights.f90 \
    $(call orders,$(SA)) $(SA)/asvestas_solid_angle.f90 \
    $(QA)/$(PLATFORM)/interfaces.f90 $(call orders,$(QA)) $(QA)/quatapprox.f90 \
    $(LP)/vr_reference.f90 $(call orders,$(LP)) $(LP)/lp_regions.f90 \
    $(addprefix $(LP)/,lap3d_layerpot.f90 lap3d_close.f90 sto3d_close.f90 helm3d_layerpot.f90 helm3d_close.f90 sto3d_layerpot.f90 layerpot.f90)
ORDER_SRC := src/rrq16_mod.f90 src/rrq8_mod.f90 src/rrq4_mod.f90
KERNELS := $(OUT)/kernels.stamp
F_OBJ := $(foreach f,$(FORTRAN),$(OUT)/$(subst /,_,$(f)).o)
DIRS := $(addsuffix /$(PLATFORM),$(PG) $(QA) $(RF) $(SSQ) $(LINE) $(SA) $(LP))
NATIVE := $(LQ)/lap3d_simd.c $(patsubst $(ROOT)/%,%,$(foreach d,$(DIRS),$(wildcard $(ROOT)/$(d)/*.c $(ROOT)/$(d)/*.S)))
CPU_OBJ := $(addprefix $(OUT)/,$(addsuffix .o,$(NATIVE)))
# Direct patch calls link the CPU stubs. GPU builds supply the real entry points instead.
STUB_OBJ := $(addprefix $(OUT)/,$(addsuffix .gpu.o,$(PG) $(LP) $(QA) $(LINE) $(SA)))
OBJ := $(CPU_OBJ) $(STUB_OBJ)
MESH_SRC := src/rrq_device.f90 src/rrq_mod.f90
GPU_INC := -I$(ROOT)/src -I$(ROOT)/$(LQ) -I$(ROOT)/$(QA_SRC)
MESH_FLAGS := $(DEFS) -fopenmp
.DELETE_ON_ERROR:
# One native GPU backend per platform. Device tables are shared with the mesh interface.
ifeq ($(PLATFORM),apple_arm64)
GPU := metal
GPU_CPP := -DRRQ_METAL
GPU_TABLES := $(addprefix src/apple_metal/,rrq16_metal.f90 rrq16_sources.f90 rrq8_metal.f90 rrq8_tables.f90) src/rrq4_tables.f90
METAL_DIRS := $(addsuffix /apple_metal,src $(PG) $(LP) $(QA) $(RF) $(SSQ) $(LINE) $(SA))
METAL_SRC := $(patsubst $(ROOT)/%,%,$(foreach d,$(METAL_DIRS),$(wildcard $(ROOT)/$(d)/*.m $(ROOT)/$(d)/*.S)))
SHADERS := $(foreach d,$(METAL_DIRS),$(wildcard $(ROOT)/$(d)/*.metal))
GPU_OBJ := $(addprefix $(OUT)/gpu/,$(addsuffix .o,$(METAL_SRC)))
GPU_LIBS := -framework Metal -framework Foundation
$(OUT)/gpu/%.m.o: $(ROOT)/%.m $(BUILD_MK)
	@mkdir -p "$(@D)"
	@$(CC) -O2 -fobjc-arc $(GPU_INC) -MMD -MP -c "$<" -o "$@"

$(OUT)/gpu/%.S.o: $(ROOT)/%.S $(SHADERS) $(BUILD_MK)
	@mkdir -p "$(@D)"
	@$(CC) -I"$(<D)" $(GPU_INC) -c "$<" -o "$@"

-include $(patsubst %.o,%.d,$(filter %.m.o,$(GPU_OBJ)))

else
GPU := cuda
GPU_CPP := -DRRQ_CUDA
GPU_TABLES := $(addprefix src/linux_cuda/,rrq16_cuda.f90 rrq8_cuda.f90) src/rrq4_tables.f90
GPU_PLAN := src/linux_cuda/rrq_cuda.f90
CUDA_ARCH ?= sm_89
NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17
GPU_LIBS ?= -lstdc++ -lcudart
CUDA_DIRS := $(addsuffix /linux_cuda,src $(RF) $(SSQ) $(LINE) $(SA) $(PG) $(QA) $(LP))
CUDA_SRC := $(patsubst $(ROOT)/%,%,$(foreach d,$(CUDA_DIRS),$(wildcard $(ROOT)/$(d)/*.cu $(ROOT)/$(d)/*.cpp)))
CUDA_INC := $(GPU_INC) -I$(ROOT)/$(PG)/include $(addprefix -I$(ROOT)/,$(CUDA_DIRS))
CUDA_COMPILE = $(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -Xcompiler=-fPIC $(CUDA_INC) -MMD -MP
CLOSE8 := $(addprefix $(OUT)/gpu/rrq8_close_,1.o 2.o 3.o)
FIT8 := $(addprefix $(OUT)/gpu/qa_steps_vr8_,1.o 2.o 3.o)
CUDA_ONCE := $(filter-out src/linux_cuda/rrq8_close.cu $(QA)/linux_cuda/steps_vr8.cu,$(CUDA_SRC))
GPU_OBJ := $(addprefix $(OUT)/gpu/,$(addsuffix .o,$(CUDA_ONCE))) $(CLOSE8) $(FIT8)
# Preserve order-16 rounding in the fitted geometry and compensated sums.
$(OUT)/gpu/src/linux_cuda/rrq16_%.cu.o $(OUT)/gpu/$(PG)/linux_cuda/steps_vr16.cu.o \
$(OUT)/gpu/$(LP)/linux_cuda/%vr16.cu.o $(OUT)/gpu/$(LINE)/linux_cuda/weights_vr16.cu.o \
$(OUT)/gpu/$(SA)/linux_cuda/angle_vr16.cu.o $(OUT)/gpu/$(SSQ)/linux_cuda/%.cu.o \
$(OUT)/gpu/$(RF)/linux_cuda/%.cu.o: NVCCFLAGS += --fmad=false
$(addprefix $(OUT)/gpu/$(QA)/linux_cuda/,setup_vr16.cu.o steps_vr16.cu.o swaps_vr16.cu.o): NVCCFLAGS += --fmad=false

$(OUT)/gpu/%.cu.o: $(ROOT)/%.cu $(BUILD_MK)
	@mkdir -p "$(@D)"
	$(CUDA_COMPILE) -c "$<" -o "$@"

$(OUT)/gpu/%.cpp.o: $(ROOT)/%.cpp $(BUILD_MK)
	@mkdir -p "$(@D)"
	$(CUDA_COMPILE) -Xcompiler=-ffp-contract=off -c "$<" -o "$@"

# Order 8 instantiates the fit and close kernels once per equation family.
$(CLOSE8): $(OUT)/gpu/rrq8_close_%.o: $(ROOT)/src/linux_cuda/rrq8_close.cu $(BUILD_MK)
$(FIT8): $(OUT)/gpu/qa_steps_vr8_%.o: $(ROOT)/$(QA)/linux_cuda/steps_vr8.cu $(BUILD_MK)
$(CLOSE8) $(FIT8):
	@mkdir -p "$(@D)"
	$(CUDA_COMPILE) -DRRQ8_FAMILY=$(lastword $(subst _, ,$(@F:.o=))) -c "$<" -o "$@"

-include $(GPU_OBJ:.o=.d)
endif

BRIDGES := $(addprefix $(ROOT)/matlab/,rrq rrq_mod patchgeom layerpot) \
    $(ROOT)/external/QuatApproximation/matlab/quatapprox \
    $(addprefix $(ROOT)/external/LineQuaaadrature/matlab/,line3_weights asvestas_solid_angle)
INTERFACES := $(addsuffix .mw,$(BRIDGES))
WRAPPERS := $(addsuffix _wrap.f90,$(BRIDGES))

PYTHON ?= python3
ifeq ($(SYSTEM),Darwin)
PY_LIBS := -framework Accelerate
else
PY_LIBS := -Wl,-Bsymbolic $(BLAS_LIBS)
endif
.PHONY: python generate
python: $(OUT)/librrq_wrap.so
$(OUT)/librrq_wrap.so: $(WRAPPERS) $(OUT)/cpu/librrq.a
	@mkdir -p "$(OUT)/python"
	cd "$(OUT)/python" && $(FC) $(FFLAGS) $(MESH_FLAGS) -I$(OUT)/cpu -I$(OUT) -I$(REF_DIR) -c $(WRAPPERS)
	$(FC) -shared -fopenmp $(addprefix $(OUT)/python/,$(notdir $(WRAPPERS:.f90=.o))) \
	    $(OUT)/cpu/librrq.a $(PY_LIBS) -o "$@"

generate:
	$(PYTHON) -B "$(ROOT)/python/pg_generate.py"
	$(PYTHON) -B "$(ROOT)/python/lp_generate.py"

ifeq ($(abspath $(firstword $(MAKEFILE_LIST))),$(BUILD_MK))
.PHONY: mex steps
mex steps:
	$(MAKE) -C "$(ROOT)/matlab" rrq_mex
endif

.PHONY: cpu mpi $(GPU)
cpu: $(OUT)/cpu/librrq.a
mpi: $(OUT)/mpi/librrq.a
$(GPU): $(OUT)/$(GPU)/librrq.a

GPU_LIBS_OUT := $(OUT)/$(GPU)/librrq.a
ifeq ($(GPU),metal)
.PHONY: mpi-metal
mpi-metal: $(OUT)/mpi-metal/librrq.a
GPU_LIBS_OUT += $(OUT)/mpi-metal/librrq.a
$(OUT)/mpi-metal/librrq.a: MESH_FC = $(MPIFC)
$(OUT)/mpi-metal/librrq.a: MESH_CPP = -DRRQ_MPI $(GPU_CPP)
endif

$(OUT)/mpi/librrq.a: MESH_FC = $(MPIFC)
$(OUT)/mpi/librrq.a: MESH_CPP = -DRRQ_MPI
$(OUT)/cpu/librrq.a $(OUT)/$(GPU)/librrq.a: MESH_FC = $(FC)
$(OUT)/$(GPU)/librrq.a: MESH_CPP = $(GPU_CPP)
$(OUT)/cpu/librrq.a $(OUT)/mpi/librrq.a: $(STUB_OBJ)
$(GPU_LIBS_OUT): TABLES = $(GPU_TABLES)
$(GPU_LIBS_OUT): PLAN = $(GPU_PLAN)
$(GPU_LIBS_OUT): $(addprefix $(ROOT)/,$(GPU_TABLES) $(GPU_PLAN)) $(GPU_OBJ)

MESH_FILES = $(ORDER_SRC) $(TABLES) $(MESH_SRC) $(PLAN) src/rrq.f90
$(OUT)/cpu/librrq.a $(OUT)/mpi/librrq.a $(GPU_LIBS_OUT): $(addprefix $(ROOT)/,$(ORDER_SRC) $(MESH_SRC) src/rrq.f90) $(KERNELS) $(CPU_OBJ)
	@mkdir -p $(@D)
	cd "$(@D)" && $(MESH_FC) $(FFLAGS) $(MESH_FLAGS) $(MESH_CPP) -I. -I$(OUT) -I$(REF_DIR) \
	    -c $(addprefix $(ROOT)/,$(MESH_FILES))
	@$(AR) rcs "$@.tmp" $(addprefix $(@D)/,$(notdir $(MESH_FILES:.f90=.o))) \
	    $(F_OBJ) $(addprefix $(REF_DIR)/,$(notdir $(REF_SRC:.f90=.o))) $(filter %.o,$^)
	@mv "$@.tmp" "$@"

$(REF_LIB): $(addprefix $(ROOT)/,$(REF_SRC) $(REF_DATA)) $(BUILD_MK)
	@mkdir -p $(@D)
	@cd "$(@D)" && $(FC) $(FFLAGS) -fdefault-integer-8 -DBIESOLVER_R64_ONLY \
	    -I$(ROOT)/$(QA_SRC) -c $(addprefix $(ROOT)/,$(REF_SRC))
	@cd "$(@D)" && $(AR) rcs "$@" $(notdir $(REF_SRC:.f90=.o))

# Unique object names keep the seven copies of orders/vr*.f90 distinct.
GENERATED := $(foreach o,16 8 4,$(PG)/orders/vr$(o)_autogen.f90 $(PG)/orders/vr$(o)_autogen.h) \
    $(addprefix $(LP)/,lap3d_kernel_autogen.f90 helm3d_kernel_autogen.f90 sto3d_kernel_autogen.f90)
$(KERNELS): $(addprefix $(ROOT)/,$(FORTRAN) $(GENERATED)) $(REF_LIB) $(BUILD_MK)
	@echo "Building patch kernels for $(PLATFORM)"
	@set -e; cd "$(OUT)"; for f in $(FORTRAN); do \
	    flags=; case "$$f" in */line3_weights.f90) flags=-fstack-arrays;; esac; \
	    $(FC) $(FFLAGS) $(DEFS) $$flags -I$(REF_DIR) -c "$(ROOT)/$$f" -o "$$(echo $$f | tr / _).o"; \
	done
	@touch "$@"

ifeq ($(PLATFORM),apple_arm64)
$(OUT)/$(LP)/apple_arm64/%.c.o: ARCH_FLAGS := -mcpu=native
endif
$(filter %8.c.o %gl4.c.o,$(OBJ)): CFLAGS += -ffp-contract=fast -fno-math-errno
$(OUT)/$(LINE)/$(PLATFORM)/line_nodal.c.o: CFLAGS += -fno-math-errno

$(OUT)/%.gpu.o: $(ROOT)/%/portable/gpu.c $(BUILD_MK)
	@mkdir -p $(@D)
	@$(CC) $(CFLAGS) -c $< -o $@

$(OUT)/%.c.o: $(ROOT)/%.c $(BUILD_MK)
	@mkdir -p $(@D)
	@$(CC) $(CFLAGS) $(ARCH_FLAGS) -MMD -MP -c $< -o $@

$(OUT)/%.S.o: $(ROOT)/%.S $(BUILD_MK)
	@mkdir -p $(@D)
	@$(CC) -O3 -c $< -o $@

-include $(CPU_OBJ:.o=.d)

# Serial surface-only Laplace DLP, one warmup and the median of five local applies.
.PHONY: benchmark
benchmark: $(OUT)/cpu/benchmark
	@export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; \
	for order in 4 8 16; do "$<" $$order || exit 1; done

$(OUT)/cpu/benchmark: $(ROOT)/test/benchmark.f90 $(OUT)/cpu/librrq.a
	@$(FC) $(FFLAGS) $(MESH_FLAGS) -I$(OUT)/cpu -I$(OUT) -I$(REF_DIR) "$<" $(OUT)/cpu/librrq.a $(BLAS_LIBS) -o "$@"
