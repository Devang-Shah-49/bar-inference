function widget:GetInfo()
  return {name='BAR State Command Proof Widget',desc='Read-only earlier-frame state and per-unit command proof',
    author='Ali Janati',layer=-1000000,enabled=true}
end
local MAX_FRAME=Spring.GetConfigInt('BarProofMaxFrame',1800)
local MAX_EVENTS=Spring.GetConfigInt('BarProofMaxEvents',2000)
local U=VFS.Include('bar_proof_common.lua',nil,VFS.RAW_FIRST)
local file,stateFile,sequence = nil,nil,0
local sampleFrames,firstSample,lastSample,gaps=0,nil,nil,0
local cadenceWritten=false
local requestedSpeed=Spring.GetConfigInt('BarProofPlaybackSpeed',1)
local speedRequested=false
local current,previous={},{}
local function emit(record)
  local line=U.json(record)
  if file then file:write(line,'\n');file:flush() end
  Spring.Echo('BAR_PROOF_WIDGET_JSON '..line)
end
function widget:Initialize()
  file=io.open('bar_state_command_widget.jsonl','w')
  stateFile=io.open('bar_state_frames.jsonl','w')
  -- Spectator visualization only; never give orders or change synced game state.
  Spring.SendCommands('specfullview 1')
  emit({kind='meta',exporter='unsynced widget earlier-frame fallback',fps=30,
    engine=Engine and Engine.version,gameVersion=Game.gameVersion,maxFrame=MAX_FRAME})
end
local function finishCadence()
  if cadenceWritten then return end
  cadenceWritten=true
  emit({kind='cadence',sampledFrames=sampleFrames,firstFrame=firstSample,lastFrame=lastSample,
    gapCount=gaps,expectedSimulationHz=30,stateFile='bar_state_frames.jsonl',
    phase='GameFrame before main simulation update'})
end
function widget:GameFrame(frame)
  if not speedRequested and requestedSpeed>1 and Spring.IsReplay() then
    speedRequested=true
    Spring.SendCommands('setspeed '..tostring(requestedSpeed))
  end
  if frame>MAX_FRAME then finishCadence(); return end
  local spec,fullView=Spring.GetSpectatingState()
  if not (spec and fullView) then return end
  if lastSample and frame~=lastSample+1 then gaps=gaps+1 end
  sampleFrames=sampleFrames+1;firstSample=firstSample or frame;lastSample=frame
  previous=current;current={}
  local all=Spring.GetAllUnits()
  for _,team in ipairs(Spring.GetTeamList()) do
    local _,_,_,_,_,ally=Spring.GetTeamInfo(team,false)
    if ally then
      current[team]={frame=frame,state=U.conservativeView(team,ally,all)}
      if stateFile then
        stateFile:write(U.json({kind='state',phase='GameFrame',frame=frame,timeSeconds=frame/30,
          viewTeam=team,state=current[team].state}), '\n')
      end
    end
  end
  if stateFile then stateFile:flush() end
end
function widget:UnitCommand(unitID,unitDefID,unitTeam,cmdID,params,opts,tag,playerID,fromSynced,fromLua)
  local frame=Spring.GetGameFrame()
  if frame>MAX_FRAME or sequence>=MAX_EVENTS then return end
  sequence=sequence+1
  local issuerTeam
  if playerID and playerID>=0 then
    local _,_,_,team=Spring.GetPlayerInfo(playerID,false)
    issuerTeam=team
  end
  local viewTeam=issuerTeam or unitTeam
  local before=current[viewTeam]
  if before and before.frame>=frame then before=previous[viewTeam] end
  emit({kind='command',phase='UnitCommand',frame=frame,timeSeconds=frame/30,sequence=sequence,
    stateFrame=before and before.frame,state=before and before.state,
    missingPreState=not before,viewTeam=viewTeam,
    command=U.command(unitID,unitDefID,unitTeam,cmdID,params,opts,tag,playerID,fromSynced,fromLua),
    timing='snapshot strictly earlier simulation frame; callback before queue mutation; not exact decision-time state'})
end
function widget:Shutdown()
  finishCadence()
  if stateFile then stateFile:close() end
  if file then file:close() end
end
