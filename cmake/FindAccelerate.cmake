# Locate Apple Accelerate (vecLib).
# Works across Xcode, CommandLineTools, Apple Silicon, and Intel macOS.

if(APPLE)
  find_library(ACCELERATE_LIBRARY Accelerate)
  find_path(ACCELERATE_INCLUDE_DIR Accelerate/Accelerate.h
            PATHS "${CMAKE_OSX_SYSROOT}/System/Library/Frameworks/Accelerate.framework/Headers"
                  "/System/Library/Frameworks/Accelerate.framework/Headers")
  include(FindPackageHandleStandardArgs)
  find_package_handle_standard_args(Accelerate DEFAULT_MSG ACCELERATE_LIBRARY)
  if(Accelerate_FOUND AND NOT TARGET Accelerate::Accelerate)
    add_library(Accelerate::Accelerate INTERFACE IMPORTED)
    set_target_properties(Accelerate::Accelerate PROPERTIES
      INTERFACE_LINK_LIBRARIES "${ACCELERATE_LIBRARY}")
  endif()
else()
  set(Accelerate_FOUND FALSE)
endif()
