// -*- mode:C++; tab-width:8; c-basic-offset:2; indent-tabs-mode:nil -*-
// vim: ts=8 sw=2 sts=2 expandtab

#include <stdio.h>
#include <string.h>
#include <iostream>
#include <gtest/gtest.h>
#include "global/global_init.h"
#include "global/global_context.h"
#include "common/ceph_context.h"
#include "common/ceph_argparse.h"
#include "include/scope_guard.h"
#include "include/stringify.h"
#include "common/errno.h"
#include "common/Formatter.h"
#include "common/ceph_json.h"
#include "common/perf_counters_collection.h"

#include "libaio_probe.h"
#include "blk/BlockDevice.h"
#include "blk/kernel/InflightTracker.h"

using namespace std;

class TempBdev {
public:
  TempBdev(uint64_t size)
    : path{get_temp_bdev(size)}
  {}
  ~TempBdev() {
    rm_temp_bdev(path);
  }
  const std::string path;
private:
  static string get_temp_bdev(uint64_t size)
  {
    static int n = 0;
    string fn = "ceph_test_bluefs.tmp.block." + stringify(getpid())
      + "." + stringify(++n);
    int fd = ::open(fn.c_str(), O_CREAT|O_RDWR|O_TRUNC, 0644);
    ceph_assert(fd >= 0);
    int r = ::ftruncate(fd, size);
    ceph_assert(r >= 0);
    ::close(fd);
    return fn;
  }
  static void rm_temp_bdev(string f)
  {
    ::unlink(f.c_str());
  }
};

TEST(KernelDevice, Ticket45337) {
  SKIP_IF_NO_LIBAIO();
   // Large (>=2 GB) writes are incomplete when bluefs_buffered_io = true

  uint64_t size = 1048576ull * 8192;
  TempBdev bdev{ size };
  
  const bool buffered = true;

  std::unique_ptr<BlockDevice> b(
    BlockDevice::create(g_ceph_context, bdev.path, NULL, NULL,
      [](void* handle, void* aio) {}, NULL));
  bufferlist bl;
  // writing a bit less than 4GB
  for (auto i = 0; i < 4000; i++) {
    string s(1048576, 'a' + (i % 28));
    bl.append(s);
  }
  uint64_t magic_offs = bl.length();
  string s(4086, 'z');
  s += "0123456789";
  bl.append(s);

  {
    int r = b->open(bdev.path);
    if (r < 0) {
      std::cerr << "open " << bdev.path << " failed" << std::endl;
      return;
    }
  }
  std::unique_ptr<IOContext> ioc(new IOContext(g_ceph_context, NULL));

  auto r = b->aio_write(0, bl, ioc.get(), buffered);
  ASSERT_EQ(r, 0);

  if (ioc->has_pending_aios()) {
    b->aio_submit(ioc.get());
    ioc->aio_wait();
  }

  char outbuf[0x1000];
  r = b->read_random(magic_offs, sizeof(outbuf), outbuf, buffered);
  ASSERT_EQ(r, 0);
  ASSERT_EQ(memcmp(s.c_str(), outbuf, sizeof(outbuf)), 0);

  b->close();
}

#if defined(HAVE_POSIXAIO)
TEST(KernelDevice, PosixAioSingleBufferCompletion) {
  // Single-aiocb async write+read round trip. Regression guard for the
  // aiocbp[0]/EV_ONESHOT completion path (already correct, but previously
  // untested) alongside the multi-iovec case below.
  uint64_t size = 1048576ull * 16;
  TempBdev bdev{ size };
  const bool buffered = false;

  std::unique_ptr<BlockDevice> b(
    BlockDevice::create(g_ceph_context, bdev.path, NULL, NULL,
      [](void* handle, void* aio) {}, NULL));
  ASSERT_EQ(b->open(bdev.path), 0);

  string s(4096, 'x');
  bufferlist wbl;
  wbl.append(s);

  std::unique_ptr<IOContext> wioc(new IOContext(g_ceph_context, NULL));
  ASSERT_EQ(b->aio_write(0, wbl, wioc.get(), buffered), 0);
  if (wioc->has_pending_aios()) {
    b->aio_submit(wioc.get());
    wioc->aio_wait();
  }

  bufferlist rbl;
  std::unique_ptr<IOContext> rioc(new IOContext(g_ceph_context, NULL));
  ASSERT_EQ(b->aio_read(0, s.size(), &rbl, rioc.get()), 0);
  if (rioc->has_pending_aios()) {
    b->aio_submit(rioc.get());
    rioc->aio_wait();
  }

  ASSERT_EQ(rbl.length(), s.size());
  ASSERT_EQ(memcmp(s.c_str(), rbl.c_str(), s.size()), 0);

  b->close();
}

TEST(KernelDevice, PosixAioMultiIovecCompletion) {
  // A write made of several separate page-aligned segments must be
  // submitted as a single aio_t whose iovec array has one entry per
  // segment. The segments are page-aligned so aio_write() does not
  // rebuild them into one contiguous buffer.
  uint64_t size = 1048576ull * 16;
  TempBdev bdev{ size };
  const bool buffered = false;

  std::unique_ptr<BlockDevice> b(
    BlockDevice::create(g_ceph_context, bdev.path, NULL, NULL,
      [](void* handle, void* aio) {}, NULL));
  ASSERT_EQ(b->open(bdev.path), 0);

  const int nseg = 8;
  const size_t seglen = 4096;
  bufferlist wbl;
  for (int i = 0; i < nseg; i++) {
    bufferptr p = buffer::create_small_page_aligned(seglen);
    memset(p.c_str(), 'a' + i, seglen);
    wbl.append(std::move(p));
  }

  std::unique_ptr<IOContext> wioc(new IOContext(g_ceph_context, NULL));
  ASSERT_EQ(b->aio_write(0, wbl, wioc.get(), buffered), 0);
  ASSERT_EQ(wioc->pending_aios.size(), 1u);
  ASSERT_EQ(wioc->pending_aios.front().iov.size(), (size_t)nseg);
  b->aio_submit(wioc.get());
  wioc->aio_wait();

  bufferlist rbl;
  std::unique_ptr<IOContext> rioc(new IOContext(g_ceph_context, NULL));
  ASSERT_EQ(b->aio_read(0, nseg * seglen, &rbl, rioc.get()), 0);
  if (rioc->has_pending_aios()) {
    b->aio_submit(rioc.get());
    rioc->aio_wait();
  }

  ASSERT_EQ(rbl.length(), nseg * seglen);
  for (int i = 0; i < nseg; i++) {
    string expected(seglen, 'a' + i);
    bufferlist chunk;
    chunk.substr_of(rbl, i * seglen, seglen);
    ASSERT_EQ(memcmp(expected.c_str(), chunk.c_str(), seglen), 0)
      << "segment " << i << " mismatch";
  }

  b->close();
}

TEST(KernelDevice, PosixAioConcurrentCompletion) {
  // Multiple independent aio_t's queued on the same IOContext before a
  // single aio_submit() -- real queue depth on the kqueue, not just
  // multiple iovecs within one lio_listio() call. This is the actual
  // scenario the EV_ONESHOT fix guards against: without it, a persistent
  // kevent completion could in principle re-fire and be misattributed to
  // a different, already-completed and already-freed aio_t.
  uint64_t size = 1048576ull * 16;
  TempBdev bdev{ size };
  const bool buffered = false;

  std::unique_ptr<BlockDevice> b(
    BlockDevice::create(g_ceph_context, bdev.path, NULL, NULL,
      [](void* handle, void* aio) {}, NULL));
  ASSERT_EQ(b->open(bdev.path), 0);

  const int ndepth = 6;
  const size_t seglen = 4096;
  std::vector<string> patterns;
  std::vector<bufferlist> wbls(ndepth);
  for (int i = 0; i < ndepth; i++) {
    patterns.push_back(string(seglen, 'a' + i));
    wbls[i].append(patterns[i]);
  }

  std::unique_ptr<IOContext> wioc(new IOContext(g_ceph_context, NULL));
  for (int i = 0; i < ndepth; i++) {
    ASSERT_EQ(b->aio_write(i * seglen, wbls[i], wioc.get(), buffered), 0);
  }
  ASSERT_EQ(wioc->num_pending.load(), ndepth)
    << "test needs genuine queue depth -- aio_write() calls were "
       "coalesced or already submitted instead of staying pending";
  if (wioc->has_pending_aios()) {
    b->aio_submit(wioc.get());
    wioc->aio_wait();
  }

  bufferlist rbl;
  std::unique_ptr<IOContext> rioc(new IOContext(g_ceph_context, NULL));
  ASSERT_EQ(b->aio_read(0, ndepth * seglen, &rbl, rioc.get()), 0);
  if (rioc->has_pending_aios()) {
    b->aio_submit(rioc.get());
    rioc->aio_wait();
  }

  ASSERT_EQ(rbl.length(), ndepth * seglen);
  for (int i = 0; i < ndepth; i++) {
    bufferlist chunk;
    chunk.substr_of(rbl, i * seglen, seglen);
    ASSERT_EQ(memcmp(patterns[i].c_str(), chunk.c_str(), seglen), 0)
      << "segment " << i << " mismatch -- possible misattributed/stale "
         "completion";
  }

  b->close();
}

#endif // HAVE_POSIXAIO

#if defined(HAVE_LIBAIO) || defined(HAVE_POSIXAIO)
TEST(KernelDevice, SortIo) {
  SKIP_IF_NO_LIBAIO();
  const uint64_t block = 4096;
  const unsigned n = 8;
  TempBdev bdev{ block * n };
  auto& conf = g_ceph_context->_conf;

  std::unique_ptr<BlockDevice> b(
    BlockDevice::create(g_ceph_context, bdev.path, NULL, NULL,
      [](void* handle, void* aio) {}, NULL));
  ASSERT_EQ(0, b->open(bdev.path));
  // KernelDevice requires an explicit close to stop its AIO thread.
  auto cleanup = make_scope_guard([&] {
    b->close();
    conf.rm_val("bdev_sort_io");
    conf.apply_changes(nullptr);
  });

  vector<char> fill(n);
  bufferlist data;
  for (unsigned i = 0; i < n; i++) {
    fill[i] = 'a' + i;
    data.append(string(block, fill[i]));
  }
  ASSERT_EQ(0, b->write(0, data, false));

  auto submitted = [](const IOContext& ioc) {
    vector<uint64_t> offsets;
    for (const auto& aio : ioc.running_aios) {
      offsets.push_back(aio.offset);
    }
    return offsets;
  };

  char next_fill = 'A';
  for (const string mode : {"on", "off", "auto"}) {
    SCOPED_TRACE("bdev_sort_io=" + mode);
    conf.set_val_or_die("bdev_sort_io", mode);
    conf.apply_changes(nullptr);
    const bool sort = mode == "on" || (mode == "auto" && b->is_rotational());
    vector<uint64_t> expected;
    for (unsigned i = 0; i < n; i++) {
      expected.push_back((sort ? i : n - 1 - i) * block);
    }

    // Reads, queued in reverse offset order.
    {
      IOContext ioc(g_ceph_context, NULL);
      vector<bufferlist> bls(n);
      for (unsigned i = n; i-- > 0; ) {
        ASSERT_EQ(0, b->aio_read(i * block, block, &bls[i], &ioc));
      }
      b->aio_submit(&ioc);
      ioc.aio_wait();
      ASSERT_EQ(expected, submitted(ioc));
      for (unsigned i = 0; i < n; i++) {
        ASSERT_EQ(string(block, fill[i]), bls[i].to_str());
      }
    }

    // Writes of new data, queued in reverse offset order.
    {
      IOContext ioc(g_ceph_context, NULL);
      for (unsigned i = n; i-- > 0; ) {
        fill[i] = next_fill++;
        bufferlist bl;
        bl.append(string(block, fill[i]));
        ASSERT_EQ(0, b->aio_write(i * block, bl, &ioc, false));
      }
      b->aio_submit(&ioc);
      ioc.aio_wait();
      ASSERT_EQ(expected, submitted(ioc));
      bufferlist bl;
      ASSERT_EQ(0, b->read(0, n * block, &bl, &ioc, false));
      string written;
      for (unsigned i = 0; i < n; i++) {
        written.append(block, fill[i]);
      }
      ASSERT_EQ(written, bl.to_str());
    }
  }
}

TEST(KernelDevice, LatencyHistograms) {
  constexpr uint64_t block = 4096;
  TempBdev bdev{ block * 8 };

  std::unique_ptr<BlockDevice> b(
    BlockDevice::create(g_ceph_context, bdev.path, NULL, NULL,
      [](void* handle, void* aio) {}, NULL, "lattest"));
  ASSERT_EQ(0, b->open(bdev.path));
  auto cleanup = make_scope_guard([&] { b->close(); });

  auto get_section = [&]() {
    JSONFormatter f(false);
    g_ceph_context->get_perfcounters_collection()->dump_formatted(
      &f, false, select_labeled_t::unlabeled, "blk-kernel-device-lattest");
    std::stringstream ss;
    f.flush(ss);
    std::string raw = ss.str();
    if (raw.empty() || raw.front() != '{') {
      raw = "{" + raw + "}";
    }
    JSONParser p;
    EXPECT_TRUE(p.parse(raw.c_str(), raw.size())) << "raw=" << raw;
    JSONObj *sec = p.find_obj("blk-kernel-device-lattest");
    EXPECT_NE(nullptr, sec);
    std::map<std::string, uint64_t> vals;
    if (sec) {
      for (auto it = sec->find_first(); !it.end(); ++it) {
        uint64_t v = 0;
        if (JSONDecoder::decode_json((*it)->get_name().c_str(), v, sec)) {
          vals[(*it)->get_name()] = v;
        }
      }
    }
    return vals;
  };

  auto sum_buckets = [](const std::map<std::string, uint64_t>& m,
                        const std::string& prefix) {
    uint64_t total = 0;
    for (const char* sfx : {"lt_1ms", "lt_2ms", "lt_5ms", "lt_10ms",
                            "lt_20ms", "lt_50ms", "lt_100ms",
                            "lt_200ms", "lt_500ms", "ge_500ms"}) {
      auto it = m.find(prefix + sfx);
      if (it != m.end()) {
        total += it->second;
      }
    }
    return total;
  };

  // 1. Sync write + flush
  bufferlist wbl;
  wbl.append(string(block, 'x'));
  ASSERT_EQ(0, b->write(0, wbl, false));
  ASSERT_EQ(0, b->flush());

  // 2. Async write + async direct read
  {
    IOContext ioc(g_ceph_context, NULL);
    bufferlist awbl;
    awbl.append(string(block, 'y'));
    ASSERT_EQ(0, b->aio_write(block, awbl, &ioc, false));
    b->aio_submit(&ioc);
    ioc.aio_wait();
  }
  {
    IOContext ioc(g_ceph_context, NULL);
    bufferlist arbl;
    ASSERT_EQ(0, b->aio_read(block, block, &arbl, &ioc));
    b->aio_submit(&ioc);
    ioc.aio_wait();
    ASSERT_EQ(string(block, 'y'), arbl.to_str());
  }

  // 3. Direct sync read
  {
    IOContext ioc(g_ceph_context, NULL);
    bufferlist rbl;
    ASSERT_EQ(0, b->read(0, block, &rbl, &ioc, false));
    ASSERT_EQ(string(block, 'x'), rbl.to_str());
  }

  auto before_buf = get_section();
  const uint64_t direct_reads_before = sum_buckets(before_buf, "read_lat_");
  const uint64_t read_bytes_before = before_buf["read_bytes"];
  const uint64_t writes_before = sum_buckets(before_buf, "write_lat_");
  const uint64_t flushes_before = sum_buckets(before_buf, "flush_lat_");

  ASSERT_GE(direct_reads_before, 2u);
  ASSERT_EQ(read_bytes_before, direct_reads_before * block);
  ASSERT_GE(writes_before, 2u);
  ASSERT_GE(before_buf["write_bytes"], 2 * block);
  ASSERT_GE(flushes_before, 1u);
  ASSERT_TRUE(before_buf.count("read_lat_sum_us"));
  ASSERT_TRUE(before_buf.count("write_lat_sum_us"));
  ASSERT_TRUE(before_buf.count("flush_lat_sum_us"));
  ASSERT_EQ(0u, before_buf["buffered_read_ops"]);
  ASSERT_EQ(0u, before_buf["io_errors"]);

  // 4. Buffered reads must NOT pollute direct read histogram or read_bytes
  {
    IOContext ioc(g_ceph_context, NULL);
    bufferlist rbl;
    ASSERT_EQ(0, b->read(0, block, &rbl, &ioc, true));
    char buf[block];
    ASSERT_EQ(0, b->read_random(0, block, buf, true));
  }

  auto after_buf = get_section();
  ASSERT_EQ(direct_reads_before, sum_buckets(after_buf, "read_lat_"));
  ASSERT_EQ(read_bytes_before, after_buf["read_bytes"]);
  ASSERT_EQ(2u, after_buf["buffered_read_ops"]);
  ASSERT_EQ(0u, after_buf["buffered_read_ge_500ms"]);

  // Wait up to 2s for _aio_thread to refresh the inflight gauge back to 0.
  for (int i = 0; i < 40 && after_buf["inflight"] != 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    after_buf = get_section();
  }
  ASSERT_EQ(0u, after_buf["inflight"]);
}

TEST(InflightTracker, OldestAgeAndWraparound) {
  InflightTracker t;
  ASSERT_EQ(0u, t.count());
  ASSERT_EQ(0u, t.oldest_age_ms(1000));

  // Start an IO at t=1000ms (tick 10, slot 10)
  uint32_t s1 = t.begin(1000);
  ASSERT_EQ(1u, t.count());
  ASSERT_EQ(0u, t.oldest_age_ms(1050));
  ASSERT_EQ(500u, t.oldest_age_ms(1500));

  // Start a newer IO at t=2000ms (tick 20, slot 20)
  uint32_t s2 = t.begin(2000);
  ASSERT_EQ(2u, t.count());
  ASSERT_EQ(1500u, t.oldest_age_ms(2500));

  // Wrap around the entire 256-slot ring (25.6s = 25600ms):
  // t=26600ms lands on tick 266 -> SAME slot 10 as s1!
  // s1's older tick (10) MUST be preserved until s1 completes.
  uint32_t s3 = t.begin(26600);
  ASSERT_EQ(s1, s3);
  ASSERT_EQ(3u, t.count());
  ASSERT_EQ(26000u, t.oldest_age_ms(27000));

  // Complete s2 and s3; s1 is still stuck in slot 10
  t.end(s2);
  t.end(s3);
  ASSERT_EQ(1u, t.count());
  ASSERT_EQ(29000u, t.oldest_age_ms(30000));

  // Complete s1; tracker becomes empty and resets cleanly
  t.end(s1);
  ASSERT_EQ(0u, t.count());
  ASSERT_EQ(0u, t.oldest_age_ms(31000));

  // New IO on slot 10 now records the fresh tick (512 -> 51200ms)
  uint32_t s4 = t.begin(51200);
  ASSERT_EQ(500u, t.oldest_age_ms(51700));
  t.end(s4);
  ASSERT_EQ(0u, t.count());
}
#endif

int main(int argc, char **argv) {
  auto args = argv_to_vec(argc, argv);
  map<string,string> defaults = {
    { "debug_bdev", "1/20" }
  };

  auto cct = global_init(&defaults, args, CEPH_ENTITY_TYPE_CLIENT,
			 CODE_ENVIRONMENT_UTILITY,
			 CINIT_FLAG_NO_DEFAULT_CONFIG_FILE);
  common_init_finish(g_ceph_context);
  g_ceph_context->_conf.set_val(
    "enable_experimental_unrecoverable_data_corrupting_features",
    "*");
  g_ceph_context->_conf.apply_changes(nullptr);

  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
