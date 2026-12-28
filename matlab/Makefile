# Run make mex, or make mex CPU_ONLY=1 to omit Metal or CUDA.
include ../src/Makefile
.DEFAULT_GOAL := mex
MATLAB_DIR := $(ROOT)/matlab
MWRAP ?= $(or $(shell command -v mwrap),$(firstword $(wildcard $(HOME)/git/mwrap/mwrap $(HOME)/mwrap/mwrap)),mwrap)
ifeq ($(PLATFORM),apple_arm64)
MATLAB ?= $(lastword $(sort $(wildcard /Applications/MATLAB_R*.app)))
MEX_EXT := mexmaca64
MEX_LINK = clang++ -bundle -Wl,-undefined,dynamic_lookup
MEX_LIBS = "$(shell $(FC) -print-libgcc-file-name)" -L"$(dir $(shell $(FC) -print-file-name=libgfortran.dylib))" \
    -lgfortran -lquadmath -framework Accelerate
else
MATLAB ?= $(shell dirname "$$(dirname "$$(readlink -f "$$(command -v matlab)")")")
MEX_EXT := mexa64
MEX_LINK = $(FC) -shared -Wl,-z,defs -Wl,--version-script="$(MATLAB)/extern/lib/glnxa64/mexFunction.map"
MEX_LIBS = $(BLAS_LIBS) -L"$(MATLAB)/bin/glnxa64" -lmex -lmx
CPU_ONLY ?= $(if $(shell command -v $(NVCC)),0,1)
endif
MESH := $(OUT)/mesh
DEVICE := $(if $(filter 1,$(CPU_ONLY)),cpu,$(GPU))
MESH_LIB := $(OUT)/$(DEVICE)/librrq.a
GATEWAY_FLAGS := -std=gnu17 -Wno-deprecated-non-prototype -O2 -fPIC -DMATLAB_MEX_FILE -DMWF77_UNDERSCORE1 -I"$(MATLAB)/extern/include"

BRIDGES := $(addprefix $(MATLAB_DIR)/,rrq rrq_mod patchgeom layerpot) \
    $(ROOT)/external/QuatApproximation/matlab/quatapprox \
    $(addprefix $(ROOT)/external/LineQuaaadrature/matlab/,line3_weights asvestas_solid_angle)
INTERFACES := $(addsuffix .mw,$(BRIDGES))
WRAPPERS := $(addsuffix _mex.f90,$(BRIDGES))

.PHONY: mex steps rrq_mex rrq16_mex rrq8_mex
mex: rrq_mex rrq16_mex rrq8_mex
steps: rrq_mex

# A single gateway keeps the plan, reference tables and Metal classes in one loaded image.
rrq_mex: $(WRAPPERS) $(INTERFACES) $(MESH_LIB)
	@echo "Building rrq_mex for $(MATLAB) ($(DEVICE))"
	@mkdir -p "$(MESH)"
	@"$(MWRAP)" -c99complex -mex rrq_mex -mb $(INTERFACES)
	@"$(MWRAP)" -c99complex -mex rrq_mex -c "$(MESH)/gateway.c" $(INTERFACES)
	@$(CC) $(GATEWAY_FLAGS) -c "$(MESH)/gateway.c" -o "$(MESH)/gateway.o"
	@cd "$(MESH)" && $(FC) $(FFLAGS) $(MESH_FLAGS) -I$(OUT)/$(DEVICE) -I$(OUT) -I$(REF_DIR) -c $(WRAPPERS)
	@$(MEX_LINK) $(MESH)/gateway.o $(addprefix $(MESH)/,$(notdir $(WRAPPERS:.f90=.o))) $(MESH_LIB) \
	    $(if $(filter $(GPU),$(DEVICE)),$(GPU_LIBS)) $(MEX_LIBS) -lgomp -o "$(MESH)/rrq_mex.$(MEX_EXT)"
	@mv "$(MESH)/rrq_mex.$(MEX_EXT)" "$(MATLAB_DIR)/"

rrq16_mex rrq8_mex: %_mex: %_mex.f90 %.mw $(CORE_LIB) $(OBJ)
	@echo "Building $@ for $(MATLAB)"
	@"$(MWRAP)" -c99complex -mex $@ -mb $*.mw
	@"$(MWRAP)" -c99complex -mex $@ -c "$(OUT)/$@.c" $*.mw
	@$(CC) $(GATEWAY_FLAGS) \
	    -c "$(OUT)/$@.c" -o "$(OUT)/$@_gateway.o"
	@$(FC) $(FFLAGS) -J$(OUT) -I$(OUT) -I$(REF_DIR) -c "$<" -o "$(OUT)/$@.o"
	@$(MEX_LINK) "$(OUT)/$@_gateway.o" "$(OUT)/$@.o" $(CORE_LIB) $(REF_LIB) $(OBJ) \
	    $(MEX_LIBS) -o "$(OUT)/$@.$(MEX_EXT)"
	@mv "$(OUT)/$@.$(MEX_EXT)" "$(MATLAB_DIR)/"
