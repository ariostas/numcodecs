# cython: embedsignature=True
# cython: profile=False
# cython: linetrace=False
# cython: binding=False
# cython: language_level=3


from libc.stdint cimport uint8_t
from libc.string cimport memset

from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from cpython.memoryview cimport PyMemoryView_GET_BUFFER

from .compat_ext cimport PyBytes_RESIZE, ensure_continguous_memoryview

from .compat import ensure_contiguous_ndarray
from .abc import Codec


cdef extern from "lz4.h":

    const char* LZ4_versionString() nogil


cdef extern from "lz4frame.h":

    ctypedef size_t LZ4F_errorCode_t

    unsigned LZ4F_isError(LZ4F_errorCode_t code) nogil
    const char* LZ4F_getErrorName(LZ4F_errorCode_t code) nogil

    ctypedef struct LZ4F_frameInfo_t:
        int blockSizeID
        int blockMode
        int contentChecksumFlag
        int frameType
        unsigned long long contentSize
        unsigned dictID
        int blockChecksumFlag

    ctypedef struct LZ4F_preferences_t:
        LZ4F_frameInfo_t frameInfo
        int compressionLevel
        unsigned autoFlush
        unsigned favorDecSpeed
        unsigned reserved[3]

    ctypedef struct LZ4F_dctx:
        pass

    int LZ4F_VERSION

    size_t LZ4F_compressFrameBound(size_t srcSize,
                                    const LZ4F_preferences_t* preferencesPtr) nogil
    size_t LZ4F_compressFrame(void* dstBuffer, size_t dstCapacity,
                               const void* srcBuffer, size_t srcSize,
                               const LZ4F_preferences_t* preferencesPtr) nogil

    LZ4F_errorCode_t LZ4F_createDecompressionContext(LZ4F_dctx** dctxPtr,
                                                      unsigned version) nogil
    LZ4F_errorCode_t LZ4F_freeDecompressionContext(LZ4F_dctx* dctx) nogil
    size_t LZ4F_getFrameInfo(LZ4F_dctx* dctx,
                              LZ4F_frameInfo_t* frameInfoPtr,
                              const void* srcBuffer,
                              size_t* srcSizePtr) nogil
    size_t LZ4F_decompress(LZ4F_dctx* dctx,
                            void* dstBuffer, size_t* dstSizePtr,
                            const void* srcBuffer, size_t* srcSizePtr,
                            const void* dOptPtr) nogil


VERSION_STRING = LZ4_versionString()
VERSION_STRING = str(VERSION_STRING, 'ascii')
__version__ = VERSION_STRING
DEFAULT_ACCELERATION = 1


def compress(source, int acceleration=DEFAULT_ACCELERATION):
    """Compress data.

    Parameters
    ----------
    source : bytes-like
        Data to be compressed. Can be any object supporting the buffer
        protocol.
    acceleration : int
        Acceleration level. The larger the acceleration value, the faster the algorithm, but also
        the lesser the compression.

    Returns
    -------
    dest : bytes
        Compressed data in LZ4 frame format, compatible with other LZ4 implementations.

    """

    cdef:
        memoryview source_mv
        const Py_buffer* source_pb
        const void* source_ptr
        size_t source_size
        bytes dest
        char* dest_ptr
        size_t dest_capacity, compressed_size
        LZ4F_preferences_t prefs

    # check level
    if acceleration <= 0:
        acceleration = DEFAULT_ACCELERATION

    # setup source buffer
    source_mv = ensure_continguous_memoryview(source)
    source_pb = PyMemoryView_GET_BUFFER(source_mv)
    source_ptr = source_pb.buf
    source_size = source_pb.len

    try:

        # setup LZ4 frame preferences
        memset(&prefs, 0, sizeof(LZ4F_preferences_t))
        # Convert acceleration to compressionLevel:
        # acceleration=1 -> compressionLevel=0 (default fast mode)
        # acceleration=N>1 -> compressionLevel=1-N (fast acceleration mode)
        prefs.compressionLevel = 1 - acceleration
        # Store content size in frame header for compatibility with other implementations
        prefs.frameInfo.contentSize = source_size

        # setup destination
        dest_capacity = LZ4F_compressFrameBound(source_size, &prefs)
        dest = PyBytes_FromStringAndSize(NULL, dest_capacity)
        dest_ptr = PyBytes_AS_STRING(dest)

        # perform compression
        with nogil:
            compressed_size = LZ4F_compressFrame(dest_ptr, dest_capacity,
                                                  source_ptr, source_size, &prefs)

    finally:
        pass

    # check compression was successful
    if LZ4F_isError(compressed_size):
        raise RuntimeError('LZ4 compression error: %s' % LZ4F_getErrorName(compressed_size))

    # resize after compression
    PyBytes_RESIZE(dest, compressed_size)

    return dest


def decompress(source, dest=None):
    """Decompress data.

    Parameters
    ----------
    source : bytes-like
        Compressed data in LZ4 frame format. Can be any object supporting the buffer protocol.
    dest : array-like, optional
        Object to decompress into.

    Returns
    -------
    dest : bytes
        Object containing decompressed data.

    """
    cdef:
        memoryview source_mv
        const Py_buffer* source_pb
        const uint8_t* source_ptr
        size_t source_size
        LZ4F_dctx* dctx
        LZ4F_frameInfo_t frame_info
        LZ4F_errorCode_t err
        size_t header_size, dest_size
        size_t src_remaining, dst_written, src_pos, dst_pos
        uint8_t* dest_ptr
        memoryview dest_mv
        Py_buffer* dest_pb
        object result

    # setup source buffer
    source_mv = ensure_continguous_memoryview(source)
    source_pb = PyMemoryView_GET_BUFFER(source_mv)
    source_ptr = <const uint8_t*>source_pb.buf
    source_size = source_pb.len

    # create decompression context
    err = LZ4F_createDecompressionContext(&dctx, LZ4F_VERSION)
    if LZ4F_isError(err):
        raise RuntimeError('LZ4 decompression error: %s' % LZ4F_getErrorName(err))

    try:

        # get frame info (consumes the header bytes)
        header_size = source_size
        memset(&frame_info, 0, sizeof(LZ4F_frameInfo_t))
        with nogil:
            err = LZ4F_getFrameInfo(dctx, &frame_info, source_ptr, &header_size)
        if LZ4F_isError(err):
            raise RuntimeError('LZ4 decompression error: %s' % LZ4F_getErrorName(err))

        # determine destination size from frame header
        dest_size = <size_t>frame_info.contentSize

        # setup destination buffer
        if dest is None:
            if dest_size == 0:
                # content size not stored in frame header; use conservative upper bound
                dest_size = source_size * 255
                if dest_size == 0:
                    dest_size = 1
            result = PyBytes_FromStringAndSize(NULL, dest_size)
            dest_ptr = <uint8_t*>PyBytes_AS_STRING(result)
        else:
            result = None
            dest_1d = ensure_contiguous_ndarray(dest)
            dest_mv = memoryview(dest_1d)
            dest_pb = PyMemoryView_GET_BUFFER(dest_mv)
            dest_ptr = <uint8_t*>dest_pb.buf
            dest_size = dest_pb.len

        # decompress starting after the frame header
        src_pos = header_size
        dst_pos = 0

        while src_pos < source_size:
            src_remaining = source_size - src_pos
            dst_written = dest_size - dst_pos
            with nogil:
                err = LZ4F_decompress(dctx, dest_ptr + dst_pos, &dst_written,
                                       source_ptr + src_pos, &src_remaining, NULL)
            if LZ4F_isError(err):
                raise RuntimeError('LZ4 decompression error: %s' % LZ4F_getErrorName(err))
            src_pos += src_remaining
            dst_pos += dst_written
            if err == 0:
                break  # frame complete

    finally:
        LZ4F_freeDecompressionContext(dctx)

    if result is not None:
        PyBytes_RESIZE(result, dst_pos)
        return result

    return dest



class LZ4(Codec):
    """Codec providing compression using LZ4.

    Parameters
    ----------
    acceleration : int
        Acceleration level. The larger the acceleration value, the faster the algorithm, but also
        the lesser the compression.

    See Also
    --------
    numcodecs.zstd.Zstd, numcodecs.blosc.Blosc

    """

    codec_id = 'lz4'
    max_buffer_size = 0x7E000000

    def __init__(self, acceleration=DEFAULT_ACCELERATION):
        self.acceleration = acceleration

    def encode(self, buf):
        buf = ensure_contiguous_ndarray(buf, self.max_buffer_size)
        return compress(buf, self.acceleration)

    def decode(self, buf, out=None):
        buf = ensure_contiguous_ndarray(buf, self.max_buffer_size)
        return decompress(buf, out)

    def __repr__(self):
        r = '%s(acceleration=%r)' % \
            (type(self).__name__,
             self.acceleration)
        return r
