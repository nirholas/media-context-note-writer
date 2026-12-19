# Synthetic smoke-test set

**These are not real X posts.** The post text in `posts.json` is invented for the live
smoke test of the Grok layer (`mcnw eval smoke`, run on 2026-12-19). Three posts
deliberately miscaption a well-known public-domain news photo (wrong place and time);
one control post captions its photo correctly. Nothing here is
used to tune thresholds or to measure precision: that needs the real eval set
(`mcnw eval record` and `mcnw eval replay`, an owner action).

The images were downloaded from Wikimedia Commons on 2026-12-19 and re-encoded the way a
repost would be (longest side 1024 px, JPEG quality 80, metadata stripped). All four are
in the public domain as works of the United States federal government.

| File | Commons page | What it shows (per Commons) | Author | Licence | SHA-256 of our copy |
| --- | --- | --- | --- | --- | --- |
| `media/msh1980.jpg` | https://commons.wikimedia.org/wiki/File:Mount_St._Helens_05-18-1980.jpg | Eruption of Mount St. Helens, Washington, USA, 18 May 1980 | Austin Post, USGS | Public domain (US federal government work) | `5807ff9d451a2de031a2696f3845d36bbc6cbb3456d36cb7394f65bab77cd796` |
| `media/katrina2005.jpg` | https://commons.wikimedia.org/wiki/File:KatrinaNewOrleansFlooded_edit2.jpg | Interstate 10 at West End Boulevard, New Orleans, flooded after Hurricane Katrina, 29 August 2005 | Petty Officer 2nd Class Kyle Niemi, US Coast Guard | Public domain (US federal government work) | `0880feb0312ad9ed684a7954039c60066be4bee6826874e72ccfcfc5473ad17e` |
| `media/yellowstone1988.jpg` | https://commons.wikimedia.org/wiki/File:Smoke_billows_from_1988_Yellowstone_fires.jpg | Smoke from a fire line during the 1988 Yellowstone fires, Yellowstone National Park, USA | Jim Peaco, US National Park Service | Public domain (US federal government work) | `42bb40f5065bedf0a07a2bba8ed7eab819eb63372381a4d8c3217ce3334d73a9` |
| `media/aldrin1969.jpg` | https://commons.wikimedia.org/wiki/File:Aldrin_Apollo_11_original.jpg | Buzz Aldrin on the Moon, Apollo 11, July 1969 | Neil Armstrong, NASA | Public domain (US federal government work) | `e0f5761f75d60a79bdfaf0cb29fa7b0232bd50dcbfab0b6f396a983ac033cb15` |

Synthetic post text, per file:

| Post | Invented caption | Truth |
| --- | --- | --- |
| `synthetic-msh1980` | eruption "in Iceland right now near Grindavik" | Mount St. Helens, USA, 1980 |
| `synthetic-katrina2005` | "Valencia, Spain is completely underwater today" | New Orleans, USA, 2005 |
| `synthetic-yellowstone1988` | wildfire smoke "outside Los Angeles tonight" | Yellowstone, USA, 1988 |
| `synthetic-aldrin1969-control` | Buzz Aldrin, Apollo 11, July 1969 (correct) | same |
