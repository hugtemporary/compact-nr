DLSS 5 loader with Compact Neural Rendering - TEST BUILD @VERSION@
==================================================================

FOR LARPMOREBETTER 0.9.0 ("MOONSHOT"). It is made for that program and tested in nothing else: not a mod for games in
general, and not a replacement for the nvngx_dlssnr.dll of a game. The builds before this one were for 0.8.1; this one has
not been tried there.

A small neural network that re-renders the game's finished picture, before the interface is drawn over it. It runs in the
released LarpMoreBetter 0.9.0 without changing any of its files, and writes a log that helps us improve it.

Needs: LarpMoreBetter 0.9.0, an NVIDIA RTX card (20, 30, 40 or 50), DLSS or DLSS Ray Reconstruction on in the game (its motion vectors
are used), HDR output off.

INSTALL
  1. Open the folder "mods" in your LarpMoreBetter folder (beside larp.exe; make it if it is not there).
  2. Copy into it the two files of this package's "mods" folder:
         dlss5-loader.dll    the mod: brings the network into the game, the panel, the logs
         compact-nr.dll      the network, with its model inside
  3. Start the game as usual.
Remove the two to uninstall, and the folder dlss5-loader, which holds the reports. Nothing else is touched: no file of
LarpMoreBetter, no registry value.

IN THE GAME
  F2 opens and closes the panel. Up/Down choose, Left/Right change (Shift: five steps), Enter switches, Backspace puts
  the default back. Another key: "key = F3" in mods\dlss5-loader.ini.
  "Compare" shows the game's picture on the left half and the network's on the right.
  "Faster" (new, off at first) reuses part of the work of the last frame: about 0.7 ms less a frame on an RTX 5060 Laptop. The picture
  changes a little. Please switch it on and off while you move and tell us if you see flicker, trails or patches of wrong tone.
  Five settings change the picture: Intensity (how much the network changes it), Style (0, 1 or 2), Local tone, Structure
  and Skin structure (faces; it follows Structure until you move it).

WHAT HELPS US MOST
  - Something looks wrong: open the panel and choose "Mark this moment in the log". It keeps the picture before and after
    the network, and all settings.
  - Something flickers, smears or trails: choose "Record a few frames" while it happens. It keeps four frames in a row,
    20 to 30 MB in the report.
  - At the end: "Make a report file to share". The panel gives its name:
        mods\dlss5-loader\reports\dlss5-report-....zip
    Send us that file. Nothing is ever sent by itself.
  The report holds: the times of the frames, your card, driver, processor and Windows version, the settings, the marks and
  sequences YOU made (they are pictures of your game), and the logs. Your user name and your computer's name are taken
  out of the logs. It is a plain zip: look into it before you send it.

KNOWN
  - With HDR output the network stands aside.
  - Menus and loading screens are left as they are.
  - The network takes about 0.5 GB of card memory at 1920x1080 on an RTX 40 or 50, 0.6 GB on an RTX 20 or 30: less than half of before. It
    starts when about 0.7 GB (0.8) is free. When there is no room the panel says NOT RUNNING and the network starts by itself later, when there is.
    Switching the network off gives its memory back after five seconds.
  - After a change of the DLSS mode, restart the game: on an 8 GB card it fell to a few frames a second when DLSS was
    changed during play, with the network on or off, and ran normally on the same mode after a restart.
  - RTX 20, 30 and 40: this build has run on none of them, only on an RTX 5060 Laptop GPU. The RTX 30 code is new (INT8): on that
    card it takes about a quarter less time than the code before it, which took 15.5 ms a frame at 1920x1080 on an RTX 3060.
    To go back to the old one: the environment variable NR_INT8=0 before the game starts.

TEST YOUR CARD WITHOUT THE GAME
  The folder "card-test" times the network on your card with no game running (it does not need LarpMoreBetter): it checks
  the picture, measures a frame at 1920x1080 and searches the fastest settings for your card. Python 3.8 or newer is all
  it needs. Open a terminal in that folder, then:
         python card_test.py
  and send us card_test_result.txt. More in card-test\README.txt.

Not made by NVIDIA and not affiliated with it. The network is our own small one, distilled from NVIDIA's; only this one can
be loaded today.

Source and licence (GPL v3): the compact-nr repository on GitHub
The folder "licenses" holds the notices of the third-party parts.
