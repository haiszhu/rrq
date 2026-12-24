# Apple Silicon. Run make mex, or make mex CPU_ONLY=1.
include ../test/rrq16/Makefile.rrq16
.DEFAULT_GOAL := mex

MESH := $(OUT)/mesh
MESH_SRC := src/rrq_device.f90 src/rrq_cpu.f90
ifneq ($(CPU_ONLY),1)
MESH_SRC += $(addprefix src/apple_metal/,rrq16_metal.f90 rrq16_sources.f90 rrq8_metal.f90 rrq8_tables.f90 rrq_metal.f90)
MESH_FLAGS := -DRRQ_METAL
METAL := src/apple_metal/rrq16_metal src/apple_metal/rrq8_metal $(LP)/apple_metal/lap3d_mid $(QA)/apple_metal/qa16_metal \
    $(LQ)/linepot16/apple_metal/linepot16_metal $(LQ)/rootfinder16/apple_metal/rf16_metal \
    $(LQ)/solidangle16/apple_metal/sa16_metal $(LQ)/ssqmoments16/apple_metal/ssq16_metal
METAL_OBJ := $(addprefix $(MESH)/,$(addsuffix .m.o,$(METAL)) $(addsuffix .embed.o,$(METAL)))
METAL_LIBS := -framework Metal -framework Foundation
endif
MESH_SRC += src/rrq.f90 src/rrq_mex.f90

.PHONY: rrq_mex
mex: rrq_mex

rrq_mex: $(CORE_LIB) $(OBJ) $(METAL_OBJ) $(addprefix $(ROOT)/,$(MESH_SRC)) rrq.mw
	@echo "Building rrq_mex for $(MATLAB)"
	@mkdir -p "$(MESH)"
	@"$(MWRAP)" -c99complex -mex rrq_mex -mb rrq.mw
	@"$(MWRAP)" -c99complex -mex rrq_mex -c "$(MESH)/gateway.c" rrq.mw
	@$(CC) -O2 -DMATLAB_MEX_FILE -DMWF77_UNDERSCORE1 -I"$(MATLAB)/extern/include" \
	    -c "$(MESH)/gateway.c" -o "$(MESH)/gateway.o"
	@cd "$(MESH)" && $(FC) $(FFLAGS) -fopenmp -ffree-line-length-none $(MESH_FLAGS) \
	    -I$(OUT) -I$(REF_DIR) -c $(addprefix $(ROOT)/,$(MESH_SRC))
	@$(MEX_LINK) $(MESH)/gateway.o $(addprefix $(MESH)/,$(notdir $(MESH_SRC:.f90=.o))) \
	    $(CORE_LIB) $(REF_LIB) $(OBJ) $(METAL_OBJ) $(METAL_LIBS) $(MEX_LIBS) -lgomp \
	    -o "$(MESH)/rrq_mex.mexmaca64"
	@mv "$(MESH)/rrq_mex.mexmaca64" "$(MATLAB_DIR)/"

$(MESH)/%.m.o: $(ROOT)/%.m Makefile
	@mkdir -p "$(@D)"
	@$(CC) -O2 -fobjc-arc -MMD -MP -c "$<" -o "$@"

$(MESH)/%.embed.o: $(ROOT)/%.S $(wildcard $(addsuffix *.metal,$(dir $(addprefix $(ROOT)/,$(METAL))))) Makefile
	@mkdir -p "$(@D)"
	@$(CC) -I"$(<D)" -c "$<" -o "$@"

-include $(patsubst %.o,%.d,$(filter %.m.o,$(METAL_OBJ)))
