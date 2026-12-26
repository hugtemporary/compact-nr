The DLSS5 network on your AMD card, without a game: one program, one file back
==============================================================================

What this is: a test of the part of the DLSS5 drop-in that runs on cards that are not NVIDIA's (Vulkan compute shaders).
It has never run on an AMD card. The test finds out whether it does, whether the picture is right, and how long a frame
takes. Nothing is installed, nothing is sent anywhere, no game is needed. The one result file is yours to send.

You need
  - an AMD Radeon RX 6000, 7000 or 9000 (RDNA 2, 3 or 4), Windows 10 or 11, a current Adrenalin driver
  - about 3 GB of free graphics memory

Steps
  1. Unzip into a folder of its own, for example C:\nrtest.
  2. Close what uses the graphics card (games, browsers with video); plug a laptop in.
  3. Double-click vulkan_card_test.exe. Windows may say that it does not know the program: it is not signed
     ("More info", "Run anyway"). It takes about five minutes; the first run waits while the driver compiles the shaders.
     The screen may stutter. It ends by itself.
     Short of time: open a terminal in the folder and run   vulkan_card_test.exe --quick   (about two minutes)
  4. Send back vulkan_card_result.txt, which it wrote beside itself, also when something failed: a failure is what we need
     to see. It holds the card, the driver, what the driver can do, and the results; no user name, no folder name.

With several graphics cards it takes the AMD card with the most memory; --device 1 names another (the numbers are at the
top of the result file). --list names the runs, --only fp8,d3d12 runs those alone.

What it runs, each in a process of its own, so that a crash in the driver ends one line and not the test: the plain shaders
(every card), FP16 matrices (RX 7000 and 9000), FP8 matrices (RX 9000), some of them with other settings, and the way
through Direct3D 12 that a game takes. "NOT MADE: this device cannot run ..." is the right answer for a path the card does
not have.

Licence: GPL v3 (LICENSE) for the program; the model inside it is its author's.
