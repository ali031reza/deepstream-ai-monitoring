
CXX := g++

DS_ROOT := /opt/nvidia/deepstream/deepstream

TARGET := libnvdsinfer_yolo11n.so

SOURCE := yolo11n_processor.cpp

CXXFLAGS := -O2 -std=c++14 -fPIC -Wall -Wextra
CXXFLAGS += -Wno-unused-parameter
CXXFLAGS += -I$(DS_ROOT)/includes
CXXFLAGS += -I$(DS_ROOT)/includes/nvdsinferserver
CXXFLAGS += $(shell pkg-config --cflags glib-2.0)

LDFLAGS := -shared
LDFLAGS += -L$(DS_ROOT)/lib
LDFLAGS += -Wl,-rpath,$(DS_ROOT)/lib

LIBS := -lnvds_meta
LIBS += $(shell pkg-config --libs glib-2.0)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

clean:
	rm -f $(TARGET)

