// Read-only macOS diagnostics. IOReport is a private, version-dependent API.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

extern "C" {
NSDictionary* IOReportCopyChannelsInGroup(NSString*, NSString*, uint64_t, uint64_t, uint64_t);
void IOReportMergeChannels(NSDictionary*, NSDictionary*, void*);
id IOReportCreateSubscription(void*, NSDictionary*, NSDictionary**, uint64_t, void*);
NSDictionary* IOReportCreateSamples(id, NSDictionary*, void*);
NSDictionary* IOReportCreateSamplesDelta(NSDictionary*, NSDictionary*, void*);
NSString* IOReportChannelGetChannelName(NSDictionary*);
int IOReportStateGetCount(NSDictionary*);
NSString* IOReportStateGetNameForIndex(NSDictionary*, int);
int64_t IOReportStateGetResidency(NSDictionary*, int);
}

namespace {
NSDictionary* channels;
id subscription;
NSDictionary* start;
std::vector<std::thread> workers;
std::atomic<bool> running(false);
std::atomic<int> ready(0);
std::atomic<uint64_t> traffic(0);

void CopyLoop(size_t size) {
  std::vector<unsigned char> a(size, 17);
  std::vector<unsigned char> b(size, 34);
  // Keep the control workload live even though the bytes are never consumed.
  auto* volatile copy = &std::memcpy;
  ++ready;
  while (running.load()) {
    copy(b.data(), a.data(), size);
    traffic.fetch_add(2 * size);
    a.swap(b);
  }
}
}  // namespace

extern "C" void Pressure(int count, size_t size) {
  running.store(false);
  for (auto& worker : workers) worker.join();
  workers.clear();
  ready.store(0);
  running.store(true);
  for (int i = 0; i < count; ++i) workers.emplace_back(CopyLoop, size);
  while (ready.load() < count) std::this_thread::yield();
}

extern "C" bool Begin() {
  @autoreleasepool {
    if (!channels) {
      channels = IOReportCopyChannelsInGroup(@"PMP0", @"DCS BW", 0, 0, 0);
      auto gpu = IOReportCopyChannelsInGroup(@"GPU Stats", @"GPU Performance States", 0, 0, 0);
      if (!channels || !gpu) return false;
      IOReportMergeChannels(channels, gpu, nullptr);
      [gpu release];
      NSDictionary* accepted = nil;
      subscription = IOReportCreateSubscription(nullptr, channels, &accepted, 0, nullptr);
      [accepted release];
    }
    if (!subscription || start) return false;
    start = IOReportCreateSamples(subscription, channels, nullptr);
    traffic.store(0);
    return start != nil;
  }
}

extern "C" char* End() {
  @autoreleasepool {
    auto bytes = traffic.load();
    auto finish = IOReportCreateSamples(subscription, channels, nullptr);
    if (!start || !finish) return nullptr;
    auto delta = IOReportCreateSamplesDelta(start, finish, nullptr);
    auto report = [NSMutableDictionary dictionary];
    report[@"cpu_bytes"] = @(bytes);
    for (NSDictionary* channel in delta[@"IOReportChannels"]) {
      auto name = IOReportChannelGetChannelName(channel);
      if (![name isEqual:@"GPUPH"] && ![name hasPrefix:@"AMCC "] &&
          ![name hasPrefix:@"AGX "]) continue;
      auto bins = [NSMutableDictionary dictionary];
      for (int i = 0; i < IOReportStateGetCount(channel); ++i) {
        NSString* key = IOReportStateGetNameForIndex(channel, i);
        if (key) bins[[key stringByTrimmingCharactersInSet:
            [NSCharacterSet whitespaceCharacterSet]]] = @(IOReportStateGetResidency(channel, i));
      }
      report[name] = bins;
    }
    [start release];
    start = nil;
    [finish release];
    [delta release];
    auto data = [NSJSONSerialization dataWithJSONObject:report options:0 error:nil];
    return strndup((const char*)data.bytes, data.length);
  }
}

extern "C" void FreeReport(char* value) { free(value); }

extern "C" int DeviceUtilization() {
  @autoreleasepool {
    auto service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
    if (!service) return -1;
    auto stats = (NSDictionary*)IORegistryEntryCreateCFProperty(
        service, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
    NSNumber* usage = stats[@"Device Utilization %"];
    int result = usage ? usage.intValue : -1;
    [stats release];
    IOObjectRelease(service);
    return result;
  }
}
