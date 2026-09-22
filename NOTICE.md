# Source attribution

The Python packet decoder implements the published Recoil demo and network formats. The custom Lua exporter uses the Recoil Lua API. The following upstream source was inspected at tag **2026.07.04**:

- [demofile.h](https://github.com/beyond-all-reason/RecoilEngine/blob/2026.07.04/rts/System/LoadSave/demofile.h): replay header and stream chunks.
- [BaseNetProtocol.cpp](https://github.com/beyond-all-reason/RecoilEngine/blob/2026.07.04/rts/Net/Protocol/BaseNetProtocol.cpp): packet serialization.
- [NetCommands.cpp](https://github.com/beyond-all-reason/RecoilEngine/blob/2026.07.04/rts/Net/NetCommands.cpp): packet dispatch and frame progression.
- [SelectedUnitsHandler.cpp](https://github.com/beyond-all-reason/RecoilEngine/blob/2026.07.04/rts/Game/SelectedUnitsHandler.cpp): selection and order batching.
- [Command.h](https://github.com/beyond-all-reason/RecoilEngine/blob/2026.07.04/rts/Sim/Units/CommandAI/Command.h): command identifiers.
- [Game.cpp](https://github.com/beyond-all-reason/RecoilEngine/blob/2026.07.04/rts/Game/Game.cpp): simulation and Lua callback ordering.
- [GlobalConstants.h](https://github.com/beyond-all-reason/RecoilEngine/blob/2026.07.04/rts/Sim/Misc/GlobalConstants.h): 30 Hz simulation frequency.
- [BAR](https://github.com/beyond-all-reason/Beyond-All-Reason/tree/8379d65f1d67320dee116cf70a2c0e989c573dca): exact game version used for the state-export proof.

The original BAR Lua loader and command gadgets were also inspected from the downloaded Rapid package. They are not redistributed here. The helper and widget under `lua/` are custom extraction code.

Related references:

- [BAR public replay archive](https://www.beyondallreason.info/replays).
- [BAR archive API source](https://github.com/beyond-all-reason/bar-db/tree/67ee6ba47354542b23edac64dc262e85521adefd).
- [Existing replay export walkthrough](https://neek-sss.gitlab.io/yarsh-technologies-blog/posts/data_from_running_replay/).
- [Existing headless setup walkthrough](https://neek-sss.gitlab.io/yarsh-technologies-blog/posts/bar_headless/).

No upstream engine source, game assets, full replay files, or full player metadata are included. The small numeric example is derived from the identified public replay and is supplied to inspect the schema and verify the join. Original tools and documentation are MIT-licensed; this does not relicense external source data or dependencies.
