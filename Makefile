CXX 	= /usr/local/cuda/bin/nvcc
CFLAGS  = -c -g -G -arch sm_70
# -c -g -G -arch sm_70
# -c -g -G -gencode=arch=compute_80,code=compute_80
INCLUDE = -I./include -I/home/kaijiang/shtns/fftw3
LIBPATH = -L./lib
LDFLAGS = -lm -ldl -lcusparse -lcusolver -lcublas -lcufft
OBJECTS	= Data AuxInput MainCollect BasicOperators DualBox \
			StableBulkPhase FftwToolkit MemFree \
			GenJacPoly ProjFourGJP CommonRotateProjBoxMat CommonFourGJP \
			SysInitVal IterPrepare IterMethod DisplayResults


all:interface
# 建立动态链接
./lib/lib%.so:./src/%.cpp
	$(CXX) $(CFLAGS) -o $@ $< $(INCLUDE) $(LDFLAGS)

./lib/lib%.so:./src/%.cu
	$(CXX) $(CFLAGS) -o $@ $< $(INCLUDE) $(LDFLAGS)

interface:$(addsuffix .so, $(addprefix ./lib/lib, $(OBJECTS))) interface.cpp
		$(CXX) -g $(INCLUDE) interface.cpp -o $@ $(LIBPATH) $(addprefix -l, $(OBJECTS)) $(LDFLAGS)
clean: 
	-rm ./lib/*.so
	-rm interface
cleanout:
	-rm ./lib/*.so
	-rm interface
	-rm -r ./result
	-rm -r ./fig
	-rm -r ./vtk
