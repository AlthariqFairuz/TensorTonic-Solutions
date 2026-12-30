## A classification problem in disguise

CLIP has no fixed list of classes. Instead every batch makes its own: for each picture, the N captions in the batch are the classes and only one is right. Every other caption in the batch is a negative example for free.

## Why both directions

Picture to caption alone would let several pictures pile up near one popular caption. Adding caption to picture asks each caption to pick out its own picture too, which keeps the two encoders balanced. CLIP, ConVIRT, and OpenCLIP all average the two losses.