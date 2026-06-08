CXX      := g++
CXXFLAGS := -std=c++17 -O3 -march=native -funroll-loops -DMAX_N=4096
TARGET   := mct
SRC      := mct_fixed.cpp
INSTANCES := mcq_clique/test_instances
TIMEOUT   := 600   # seconds per instance for the batch run

.PHONY: all clean run help

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $<
	@echo "Built: $(TARGET)  (MAX_N=4096)"

run: $(TARGET)
	./$(TARGET) $(INSTANCES) mct_results $(TIMEOUT)

clean:
	rm -f $(TARGET) mct_results.csv

help:
	@echo "Usage:"
	@echo "  make                        – compile mct_fixed.cpp"
	@echo "  make run                    – run on test_instances/ (timeout=$(TIMEOUT)s each)"
	@echo "  make run TIMEOUT=3600       – override per-instance timeout"
	@echo "  ./mct <file.clq>            – single instance (no timeout)"
	@echo "  ./mct <folder/>             – all .clq/.col files"
	@echo "  ./mct <folder/> pfx [sec]   – custom prefix and timeout"
