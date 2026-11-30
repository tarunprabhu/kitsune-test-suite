#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "backprop.h"
#include "omp.h"

extern char *strcpy();
extern void exit();

int layer_size = 0;

bpnn_write(net) BPNN* net;
{
  int i, j;

  printf("itoh\n");
  for (i = 0; i < net->input_n; i++)
    for (j = 0; j < net->hidden_n; j++)
      printf("%0.7f\n", net->input_weights[i][j]);
  printf("htod\n");
  for (i = 0; i < net->hidden_n; i++)
    for (j = 0; j < net->output_n; j++)
      printf("%0.7f\n", net->hidden_weights[i][j]);
}

backprop_face()
{
  BPNN *net;
  int i;
  float out_err, hid_err;
  net = bpnn_create(layer_size, 16, 1); // (16, 1 can not be changed)
  printf("Input layer size : %d\n", layer_size);
  load(net);
  //entering the training kernel, only one iteration
  printf("Starting training kernel\n");
  bpnn_train_kernel(net, &out_err, &hid_err);
  bpnn_write(net);
  bpnn_free(net);
  printf("Training done\n");
}

int setup(argc, argv)
int argc;
char *argv[];
{
  if(argc!=2){
  fprintf(stderr, "usage: backprop <num of input elements>\n");
  exit(0);
  }

  layer_size = atoi(argv[1]);

  int seed;

  seed = 7;
  bpnn_initialize(seed);
  backprop_face();

  exit(0);
}
