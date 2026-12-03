CXX ?= g++

DS_ROOT ?= /opt/nvidia/deepstream/deepstream
SOURCE := ../../../src/pipeline/event_capture_worker.cpp
EVENT_RULES := ../../../src/pipeline/event_rules.hpp
TARGET := build/event_capture_worker

PKG_MODULES := gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 glib-2.0
PKG_CFLAGS := $(shell pkg-config --cflags $(PKG_MODULES))
PKG_LIBS := $(shell pkg-config --libs $(PKG_MODULES))

CXXFLAGS := -O2 -std=c++17 -fPIC -Wall -Wextra
CXXFLAGS += -I$(DS_ROOT)/includes
CXXFLAGS += -I../../../src/pipeline
CXXFLAGS += $(PKG_CFLAGS)

LDFLAGS := -L$(DS_ROOT)/lib -Wl,-rpath,$(DS_ROOT)/lib
LIBS := -lnvdsgst_meta -lnvds_meta $(PKG_LIBS)

.PHONY: all event_capture_worker clean

all: event_capture_worker

event_capture_worker: $(TARGET)

$(TARGET): $(SOURCE) $(EVENT_RULES)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $(SOURCE) $(LDFLAGS) $(LIBS)

clean:
	rm -rf build
