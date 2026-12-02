NVCC        = nvcc
LCMS_DIR    = ../third_party/Little-CMS-master
LCMS_LIB    = $(LCMS_DIR)/src/.libs/liblcms2.a

NVCC_FLAGS  = -I/usr/local/cuda/include -I. -I../color_conversion -I../icc_parser -I$(LCMS_DIR)/include -gencode=arch=compute_60,code=\"sm_60\"
ifdef dbg
	NVCC_FLAGS  += -g -G
else
	NVCC_FLAGS  += -O3
endif

LD_FLAGS    = -lcudart -L/usr/local/cuda/lib64 $(LCMS_LIB) -lm -lpthread
EXE         = doublebuf
OBJ         = main.o kernel.o support.o icc_parser.o

default: $(EXE)

main.o: main.cu support.h ../color_conversion/color_converter.cuh ../icc_parser/icc_parser.hpp
	$(NVCC) -c -o $@ main.cu $(NVCC_FLAGS)

kernel.o: kernel.cu ../color_conversion/color_converter.cuh ../icc_parser/icc_parser.hpp support.h
	$(NVCC) -c -o $@ kernel.cu $(NVCC_FLAGS)

support.o: support.cu support.h
	$(NVCC) -c -o $@ support.cu $(NVCC_FLAGS)

icc_parser.o: ../icc_parser/icc_parser.cpp ../icc_parser/icc_parser.hpp
	$(NVCC) -c -o $@ ../icc_parser/icc_parser.cpp $(NVCC_FLAGS)

$(LCMS_LIB):
	cd $(LCMS_DIR) && ./configure --disable-shared --enable-static
	$(MAKE) -C $(LCMS_DIR)/src

$(EXE): $(OBJ) $(LCMS_LIB)
	$(NVCC) $(OBJ) -o $(EXE) $(LD_FLAGS) $(NVCC_FLAGS)

clean:
	rm -rf *.o $(EXE)