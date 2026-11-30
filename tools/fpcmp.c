//===- fpcmp.c - Compare floating point values in a file ------------------===//
//
// Compare the contents of two files. The contents of each file are split into
// tokens where tokens are sequences of non-whitespace characters separated by
// whitespace. Currently, this is whitespace-insensitive, so sequences of
// whitespace are ignored. Each token from the first file is compared to the
// corresponding token in the second file according to the rules below:
//
//   - If the token is a floating point value, it is compared using either an
//     absolute or relative tolerance - if one has been provided. Otherwise,
//     a strict comparison is performed.
//
//   - If the token is a string, or non-floating-point number, a strict
//     comparison is performed.
//
//===----------------------------------------------------------------------===//

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Enable debug mode globally.
static bool debug = false;

typedef enum Tolerance {
  ABSOLUTE,
  RELATIVE,
  STRICT,
} Tolerance;

static int error(const char *fmt, ...) {
  fprintf(stderr, "ERROR: ");
  va_list args;
  va_start(args, fmt);
  vfprintf(stderr, fmt, args);
  va_end(args);

  return 3;
}

static int usage() {
  printf("fpcmp [-adhr] <file> <file>\n");
  return 3;
}

static int help() {
  printf("Compare floating point values in a file\n\n");
  printf("USAGE\n\n");
  printf("    ");
  usage();
  printf("\n");
  printf("OPTIONS\n\n");
  printf("    -a <epsilon>    The absolute maximum tolerance\n");
  printf("    -d              Enable debug mode\n");
  printf("    -h              Print help\n");
  printf("    -r <epsilon>    The maximum relative tolerance allowed\n");
  printf("\n");
  printf("DESCRIPTION\n\n");
  printf("When comparing floating point values, if a tolerance is provided,\n");
  printf("two values will compare as equal if the difference between them\n");
  printf("is within the provided tolerance. The tolerance can be absolute\n");
  printf("or relative.\n");
  return 0;
}

static double parseDouble(const char *s, bool *err) {
  char *end = nullptr;
  errno = 0;
  double d = strtod(s, &end);
  if (!end || end[0] != '\0' || errno) {
    *err = true;
    return 0;
  }
  return d;
}

static long long parseInt(const char *s, bool *err) {
  char *end = nullptr;
  errno = 0;
  long long i = strtoll(s, &end, 10);
  if (!end || end[0] != '\0' || errno) {
    *err = true;
    return 0;
  }
  return i;
}

static bool isAtEnd(const char *buf, const char *end) {
  return *buf == '\0' || buf >= end;
}

static void skipWhitespace(const char **buf) {
  while (**buf != '\0' && isspace(**buf))
    ++(*buf);
}

static char *readToken(const char **buf) {
  skipWhitespace(buf);
  const char *beg = *buf;
  int len = 0;
  while (**buf != '\0' && !isspace(**buf)) {
    ++(*buf);
    ++len;
  }
  return strndup(beg, len);
}

static int compareDouble(double d1, double d2, double epsilon,
                         Tolerance tolerance) {
  switch (tolerance) {
  case ABSOLUTE:
    return fabs(d1 - d2) > epsilon;
  case RELATIVE:
    return (fabs(d1 - d2) / d1) > epsilon;
  default:
    return d1 != d2;
  }
}

static int compareInt(long long i1, long long i2, double epsilon,
                      Tolerance tolerance) {
  if (tolerance == STRICT)
    return i1 != i2;
  else
    return compareDouble(i1, i2, epsilon, tolerance);
}

static int compareString(const char *tok1, const char *tok2) {
  return strcmp(tok1, tok2);
}

static int compareTokens(const char *tok1, const char *tok2, double epsilon,
                         Tolerance tolerance) {
  if (tolerance == STRICT)
    return compareString(tok1, tok2);

  bool err1 = false;
  bool err2 = false;

  err1 = err2 = false;
  long long i1 = parseInt(tok1, &err1);
  long long i2 = parseInt(tok2, &err2);
  if (!err1 && !err2)
    return compareInt(i1, i2, epsilon, tolerance);

  err1 = err2 = false;
  double d1 = parseDouble(tok1, &err1);
  double d2 = parseDouble(tok2, &err2);
  if (!err1 && !err2)
    return compareDouble(d1, d2, epsilon, tolerance);

  // The tokens are neither integers, nor doubles. Regardless of the tolerance,
  // comapre then as strings;
  return compareString(tok1, tok2);
}

static int compare(const char *buf1, const char *buf2, double epsilon,
                   Tolerance tolerance) {
  // Do some fast checks. But strip any leading whitespace first.
  skipWhitespace(&buf1);
  skipWhitespace(&buf2);

  size_t size1 = strlen(buf1);
  size_t size2 = strlen(buf2);
  if (size1 != size2)
    return error("File sizes do not match\n");

  // If the file sizes are the same, their contents may not be. If they are,
  // return immediately.
  if (memcmp(buf1, buf2, size1) == 0)
    return 0;

  // At this point, we know that the file sizes are the same, but the contents
  // are different. Some pair of floating point values in the files may not be
  // identical, but within the specified tolerance, so we need to check.
  const char *pos1 = buf1;
  const char *pos2 = buf2;
  const char *end1 = buf1 + size1;
  const char *end2 = buf2 + size2;
  do {
    if (isAtEnd(pos1, end1) || isAtEnd(pos2, end2)) {
      skipWhitespace(&pos1);
      skipWhitespace(&pos2);
      break;
    }

    char *tok1 = readToken(&pos1);
    char *tok2 = readToken(&pos2);
    if (debug) {
      fprintf(stderr, "token: %s %s\n", tok1, tok2);
    }
    if (compareTokens(tok1, tok2, epsilon, tolerance))
      return error("Mismatch at byte %ld [%s, %s]\n", pos1 - buf1, tok1, tok2);

    free(tok1);
    free(tok2);
  } while (true);

  if (pos1 == end1 && pos2 == end2)
    return 0;
  return 1;
}

static size_t getFileSize(FILE *fp, const char *file, bool *err) {
  if (fseek(fp, 0, SEEK_END) == -1) {
    *err = true;
    error("%s: Could not seek to end of file", file);
    return 0;
  }
  size_t size = ftell(fp);
  size = ftell(fp);
  if (fseek(fp, 0, SEEK_SET) == -1) {
    *err = true;
    error("%s: Could not seek to start of file", file);
    return 0;
  }
  return size;
}

static char *loadFile(const char *file) {
  FILE *fp = fopen(file, "r");
  if (!fp) {
    error("%s: Could not open file for reading\n", file);
    return nullptr;
  }

  bool err = false;
  size_t size = getFileSize(fp, file, &err);
  if (err) {
    fclose(fp);
    return nullptr;
  }

  if (debug)
    fprintf(stderr, "%s: %ld bytes\n", file, size);

  char *buf = (char *)malloc(size + 1);
  if (size) {
    if (fread(buf, size, 1, fp) != 1) {
      error("%s: Could not read from file\n");
      fclose(fp);
      free(buf);
      return nullptr;
    }
  }
  buf[size] = '\0';

  fclose(fp);
  return buf;
}

static int run(const char *file1, const char *file2, double epsilon,
               Tolerance tolerance) {
  char *buf1 = loadFile(file1);
  if (!buf1)
    return 2;

  char *buf2 = loadFile(file2);
  if (!buf2)
    return 2;

  int result = compare(buf1, buf2, epsilon, tolerance);

  free(buf1);
  free(buf2);

  return result;
}

int main(int argc, char *argv[]) {
  double epsilon = 0;
  Tolerance tolerance = STRICT;

  bool err = false;
  const char *file1 = nullptr;
  const char *file2 = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (argv[i][0] == '-') {
      if (strlen(argv[i]) != 2)
        return error("Unsupported option '%s'\n", argv[i]);
      switch (argv[i][1]) {
      case 'a':
      case 'r':
        if (i == argc - 1)
          return error("Missing value for option '%s'\n", argv[i]);
        tolerance = argv[i][1] == 'a' ? ABSOLUTE : RELATIVE;
        epsilon = parseDouble(argv[i + 1], &err);
        if (err)
          return error("Invalid tolerance '%s'\n", argv[i + 1]);
        ++i;
        break;
      case 'd':
        debug = true;
        break;
      case 'h':
        return help();
      default:
        return error("Unknown option '%s'\n", argv[i]);
      }
    } else if (!file1) {
      file1 = argv[i];
    } else if (!file2) {
      file2 = argv[i];
    } else {
      error("Unexpected positional argument '%s'\n", argv[i]);
      return usage();
    }
  }

  if (!file1 || !file2) {
    error("Missing positional argument\n");
    return usage();
  }

  return run(file1, file2, epsilon, tolerance);
}
