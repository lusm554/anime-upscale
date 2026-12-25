// System-wide ANE energy estimate. Private IOReport API, tested on this Mac only.
#import <Foundation/Foundation.h>

extern "C" {
NSDictionary* IOReportCopyChannelsInGroup(NSString*, NSString*, uint64_t, uint64_t, uint64_t);
id IOReportCreateSubscription(void*, NSDictionary*, NSDictionary**, uint64_t, void*);
NSDictionary* IOReportCreateSamples(id, NSDictionary*, void*);
NSDictionary* IOReportCreateSamplesDelta(NSDictionary*, NSDictionary*, void*);
NSString* IOReportChannelGetChannelName(NSDictionary*);
NSString* IOReportChannelGetUnitLabel(NSDictionary*);
int64_t IOReportSimpleGetIntegerValue(NSDictionary*, int);
}

namespace {
NSDictionary* channels;
id subscription;
NSDictionary* previous;
}  // namespace

extern "C" bool StartEnergy() {
  @autoreleasepool {
    if (previous) return false;
    channels = IOReportCopyChannelsInGroup(@"Energy Model", nil, 0, 0, 0);
    if (!channels) return false;
    NSDictionary* accepted = nil;
    subscription = IOReportCreateSubscription(nullptr, channels, &accepted, 0, nullptr);
    [accepted release];
    if (!subscription) return false;
    previous = IOReportCreateSamples(subscription, channels, nullptr);
    return previous != nil;
  }
}

extern "C" int64_t ReadMillijoules() {
  @autoreleasepool {
    if (!previous) return -1;
    auto current = IOReportCreateSamples(subscription, channels, nullptr);
    if (!current) return -1;
    auto delta = IOReportCreateSamplesDelta(previous, current, nullptr);
    [previous release];
    previous = current;
    int64_t result = -1;
    for (NSDictionary* channel in delta[@"IOReportChannels"]) {
      if ([IOReportChannelGetChannelName(channel) isEqual:@"ANE0"] &&
          [IOReportChannelGetUnitLabel(channel) isEqual:@"mJ"]) {
        result = IOReportSimpleGetIntegerValue(channel, 0);
        break;
      }
    }
    [delta release];
    return result;
  }
}

extern "C" void StopEnergy() {
  @autoreleasepool {
    [previous release];
    previous = nil;
    [subscription release];
    subscription = nil;
    [channels release];
    channels = nil;
  }
}
