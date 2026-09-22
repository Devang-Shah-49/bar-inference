-- Read-only proof helpers. This file does not issue game commands.
local M = {}
local function quote(s)
  return '"' .. tostring(s):gsub('[%z\1-\31\\"]', function(c)
    local escapes = {['"']='\\"', ['\\']='\\\\', ['\n']='\\n', ['\r']='\\r', ['\t']='\\t'}
    return escapes[c] or string.format('\\u%04x', string.byte(c))
  end) .. '"'
end
function M.json(v)
  local t = type(v)
  if t == 'nil' then return 'null' end
  if t == 'boolean' then return v and 'true' or 'false' end
  if t == 'number' then
    if v ~= v or v == math.huge or v == -math.huge then return 'null' end
    return string.format('%.17g', v)
  end
  if t == 'string' then return quote(v) end
  if t ~= 'table' then return quote(tostring(v)) end
  local n, array, keys = #v, true, {}
  for k in pairs(v) do
    if type(k) ~= 'number' or k < 1 or k > n or k % 1 ~= 0 then array = false end
    keys[#keys+1] = k
  end
  local out = {}
  if array and n > 0 then
    for i=1,n do out[i] = M.json(v[i]) end
    return '[' .. table.concat(out, ',') .. ']'
  end
  table.sort(keys, function(a,b) return tostring(a) < tostring(b) end)
  for _,k in ipairs(keys) do out[#out+1] = quote(k) .. ':' .. M.json(v[k]) end
  return '{' .. table.concat(out, ',') .. '}'
end
function M.resources(team)
  local function read(which)
    local cur, storage, pull, income, expense, share, sent, received, excess = Spring.GetTeamResources(team, which)
    return {current=cur, storage=storage, pull=pull, income=income, expense=expense,
      share=share, sent=sent, received=received, excess=excess}
  end
  return {metal=read('metal'), energy=read('energy')}
end
function M.unit(id, withQueue)
  local x,y,z = Spring.GetUnitPosition(id)
  if x == nil then return nil end
  local hp,maxhp,paralyze,capture,build = Spring.GetUnitHealth(id)
  local rec = {id=id, defID=Spring.GetUnitDefID(id), teamID=Spring.GetUnitTeam(id),
    position={x,y,z}, health=hp, maxHealth=maxhp, paralyze=paralyze, capture=capture, buildProgress=build}
  if withQueue then rec.queue=Spring.GetUnitCommands(id, 16) end
  return rec
end
-- Only call this inside Spring.CallAsTeam(team,...) in the synced gadget.
function M.engineView(team)
  local units = {}
  for _,id in ipairs(Spring.GetAllUnits()) do
    local own = Spring.GetUnitTeam(id) == team
    local u = M.unit(id, own)
    if u then u.los=Spring.GetUnitLosState(id); units[#units+1]=u end
  end
  return {teamID=team, resources=M.resources(team), units=units,
    visibility='engine read-team restrictions; radar positions include engine error; no added memory'}
end
-- Widget fallback: spectator full read, then deliberately conservative filtering.
-- Drops all radar-only enemies instead of revealing their exact positions.
function M.conservativeView(team, allyTeam, allUnits)
  local units = {}
  for _,id in ipairs(allUnits) do
    local otherTeam=Spring.GetUnitTeam(id)
    local allied=otherTeam and Spring.AreTeamsAllied(team, otherTeam)
    local los=Spring.GetUnitLosState(id, allyTeam, false)
    if allied or (los and los.los) then
      local u=M.unit(id, otherTeam == team)
      if u then u.los=los; units[#units+1]=u end
    end
  end
  return {teamID=team, allyTeamID=allyTeam, resources=M.resources(team), units=units,
    visibility='allied plus current LOS only; radar-only and last-seen contacts omitted'}
end
function M.command(unitID,unitDefID,unitTeam,cmdID,params,opts,tag,playerID,fromSynced,fromLua)
  return {unitIDs={unitID}, unitDefID=unitDefID, unitTeam=unitTeam, commandID=cmdID,
    params=params, options=opts, commandTag=tag, playerID=playerID,
    fromSynced=fromSynced, fromLua=fromLua,
    granularity='one per-unit callback, not original selected-unit network batch',
    targetEncoding='raw command params; interpret using commandID, including negative build IDs'}
end
return M
